from collections import defaultdict
from datetime import datetime, timezone
from typing import Any
import numpy as np
from psycopg2.extras import execute_values
from backend.db import get_conn


def _standardize(X: np.ndarray) -> np.ndarray:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (X - mean) / std


def _dbscan(X: np.ndarray, eps: float = 0.75, min_samples: int = 2) -> np.ndarray:
    """Pure NumPy DBSCAN (Euclidean) matching scikit-learn's DBSCAN semantics."""
    n = X.shape[0]
    labels = np.full(n, -1, dtype=int)
    visited = np.zeros(n, dtype=bool)
    dists = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    cluster_id = 0

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        neighbors = list(np.where(dists[i] <= eps)[0])
        if len(neighbors) < min_samples:
            continue
        labels[i] = cluster_id
        queue = list(neighbors)
        while queue:
            j = queue.pop(0)
            if not visited[j]:
                visited[j] = True
                j_neighbors = list(np.where(dists[j] <= eps)[0])
                if len(j_neighbors) >= min_samples:
                    queue.extend(j_neighbors)
            if labels[j] == -1:
                labels[j] = cluster_id
        cluster_id += 1
    return labels


def _build_cluster_label(category: str, members: list[dict[str, Any]], min_p: float, max_p: float) -> str:
    sku_names = sorted({m["sku_name"].split(" ")[0] for m in members})
    districts = sorted({m["district"] for m in members})
    sku_part = ", ".join(sku_names[:2]) + ("+" if len(sku_names) > 2 else "")
    dist_part = ", ".join(districts[:2]) + ("+" if len(districts) > 2 else "")
    return f"{category}: {sku_part} ({dist_part}) Rs.{int(round(min_p))}-{int(round(max_p))}"


def recompute_clusters(run_id: int) -> dict[str, Any]:
    """
    Re-compute price clusters after a price_run using per-category DBSCAN
    on [price, pct_change_1h, pct_change_4h, rolling_std_4h].
    Detects created, removed, range_changed, and member_moved events in cluster_change_log.
    """
    now = datetime.now(timezone.utc)
    with get_conn() as conn:
        with conn.cursor() as cur:
            # 1. Snapshot previous clusters and memberships for change detection
            cur.execute("SELECT id, cluster_key, label, min_price, max_price, avg_price, agent_id FROM cluster")
            prev_clusters = {r["id"]: dict(r) for r in cur.fetchall()}

            cur.execute("SELECT cluster_id, sku_id, location_id FROM cluster_member")
            prev_members_raw = cur.fetchall()
            prev_member_to_cluster = {(r["sku_id"], r["location_id"]): r["cluster_id"] for r in prev_members_raw}
            prev_cluster_members: dict[int, set[tuple[int, int]]] = defaultdict(set)
            for r in prev_members_raw:
                prev_cluster_members[r["cluster_id"]].add((r["sku_id"], r["location_id"]))

            # 2. Load current prices + product + location metadata
            cur.execute(
                """
                SELECT pc.sku_id, pc.location_id, pc.price,
                       p.name AS sku_name, p.category, p.base_price,
                       l.district
                FROM price_current pc
                JOIN product p ON p.id = pc.sku_id
                JOIN location l ON l.id = pc.location_id
                ORDER BY p.category, pc.sku_id, pc.location_id
                """
            )
            items = [dict(r) for r in cur.fetchall()]
            if not items:
                return {"clusters": 0, "changes": 0, "alerts_candidates": []}

            # 3. Load last 5 history prices per (sku_id, location_id) for movement features
            cur.execute(
                """
                SELECT sku_id, location_id, price
                FROM (
                    SELECT sku_id, location_id, price,
                           ROW_NUMBER() OVER (PARTITION BY sku_id, location_id ORDER BY recorded_at DESC, id DESC) AS rn
                    FROM price_history
                ) t
                WHERE rn <= 5
                ORDER BY sku_id, location_id, rn ASC
                """
            )
            hist_map: dict[tuple[int, int], list[float]] = defaultdict(list)
            for r in cur.fetchall():
                hist_map[(r["sku_id"], r["location_id"])].append(float(r["price"]))

            # 4. Load active agents + open chat counts for load-balanced assignment
            cur.execute(
                """
                SELECT a.id, a.name,
                       COUNT(r.id) FILTER (WHERE r.state = 'AGENT_HANDOVER') AS open_chats
                FROM agent a
                LEFT JOIN retailer r ON r.assigned_agent_id = a.id
                WHERE a.active = TRUE
                GROUP BY a.id, a.name
                ORDER BY open_chats ASC, a.id ASC
                """
            )
            agents = [dict(r) for r in cur.fetchall()]
            if not agents:
                raise RuntimeError("No active agents found in database")

            # 5. Run DBSCAN per category so unrelated categories don't merge by raw rupee price
            by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for it in items:
                by_cat[it["category"]].append(it)

            new_cluster_defs: list[dict[str, Any]] = []
            for category, cat_items in sorted(by_cat.items()):
                feats = []
                for it in cat_items:
                    key = (it["sku_id"], it["location_id"])
                    hist = hist_map.get(key, [float(it["price"])])
                    curr_p = float(it["price"])
                    p1 = hist[1] if len(hist) > 1 else curr_p
                    p4 = hist[-1] if len(hist) > 1 else curr_p
                    pct_1h = (curr_p - p1) / max(p1, 1.0)
                    pct_4h = (curr_p - p4) / max(p4, 1.0)
                    vol_4h = float(np.std(hist)) / max(float(np.mean(hist)), 1.0) if len(hist) > 1 else 0.0
                    feats.append([curr_p, pct_1h * 100.0, pct_4h * 100.0, vol_4h * 100.0])

                X = np.array(feats, dtype=float)
                if len(X) >= 2:
                    X_scaled = _standardize(X)
                    labels = _dbscan(X_scaled, eps=0.75, min_samples=2)
                else:
                    labels = np.array([0])

                # Group by DBSCAN label; noise (-1) becomes its own singleton cluster so every SKU-loc has a cluster_id
                grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
                noise_idx = 0
                for item, lbl in zip(cat_items, labels):
                    if lbl == -1:
                        grouped[f"outlier_{noise_idx}"].append(item)
                        noise_idx += 1
                    else:
                        grouped[f"band_{int(lbl)}"].append(item)

                for _, members in sorted(grouped.items()):
                    prices = [float(m["price"]) for m in members]
                    min_p, max_p, avg_p = min(prices), max(prices), float(np.mean(prices))
                    member_keys = {(m["sku_id"], m["location_id"]) for m in members}
                    sig = f"{category}:{sorted(member_keys)[0][0]}:{sorted(member_keys)[0][1]}"
                    new_cluster_defs.append({
                        "category": category,
                        "members": members,
                        "member_keys": member_keys,
                        "min_price": round(min_p, 2),
                        "max_price": round(max_p, 2),
                        "avg_price": round(avg_p, 2),
                        "label": _build_cluster_label(category, members, min_p, max_p),
                        "fallback_key": sig,
                    })

            # 6. Match new clusters to previous clusters by best Jaccard overlap (>= 0.4) to preserve IDs & detect diffs
            matched_prev_ids: set[int] = set()
            assigned_clusters: list[dict[str, Any]] = []
            agent_load = {a["id"]: a["open_chats"] for a in agents}

            for cdef in new_cluster_defs:
                best_prev_id = None
                best_score = 0.0
                for pid, pkeys in prev_cluster_members.items():
                    if pid in matched_prev_ids:
                        continue
                    inter = len(cdef["member_keys"] & pkeys)
                    union = len(cdef["member_keys"] | pkeys)
                    score = inter / union if union else 0.0
                    if score > best_score:
                        best_score = score
                        best_prev_id = pid

                if best_prev_id is not None and best_score >= 0.4:
                    matched_prev_ids.add(best_prev_id)
                    cdef["matched_prev_id"] = best_prev_id
                    cdef["agent_id"] = prev_clusters[best_prev_id]["agent_id"] or agents[0]["id"]
                else:
                    cdef["matched_prev_id"] = None
                    # Load-balanced agent assignment
                    chosen_agent = min(agent_load.keys(), key=lambda aid: (agent_load[aid], aid))
                    agent_load[chosen_agent] += 1
                    cdef["agent_id"] = chosen_agent

                assigned_clusters.append(cdef)

            # 7. Clear old cluster_member rows and upsert clusters
            cur.execute("DELETE FROM cluster_member")

            change_events: list[tuple[int | None, str, str, str]] = []
            alert_candidates: list[dict[str, Any]] = []

            # Removed clusters
            for pid, pinfo in prev_clusters.items():
                if pid not in matched_prev_ids:
                    change_events.append((
                        None,
                        pinfo["label"],
                        "removed",
                        f"Cluster '{pinfo['label']}' removed/merged after run #{run_id}",
                    ))
                    cur.execute("DELETE FROM cluster WHERE id = %s", (pid,))

            member_insert_vals = []
            for idx, cdef in enumerate(assigned_clusters):
                pid = cdef["matched_prev_id"]
                if pid is not None:
                    old = prev_clusters[pid]
                    old_avg = float(old["avg_price"])
                    new_avg = cdef["avg_price"]
                    cur.execute(
                        """
                        UPDATE cluster
                        SET label = %s, method = 'dbscan', min_price = %s, max_price = %s,
                            avg_price = %s, agent_id = %s, updated_at = %s
                        WHERE id = %s
                        """,
                        (cdef["label"], cdef["min_price"], cdef["max_price"], new_avg, cdef["agent_id"], now, pid),
                    )
                    cid = pid
                    if abs(new_avg - old_avg) >= 1.0 or abs(cdef["min_price"] - float(old["min_price"])) >= 1.0 or abs(cdef["max_price"] - float(old["max_price"])) >= 1.0:
                        pct = ((new_avg - old_avg) / max(old_avg, 1.0)) * 100.0
                        change_events.append((
                            cid,
                            cdef["label"],
                            "range_changed",
                            f"Avg Rs.{old_avg:.0f} -> Rs.{new_avg:.0f} ({pct:+.1f}%), range Rs.{cdef['min_price']:.0f}-{cdef['max_price']:.0f}",
                        ))
                        alert_candidates.append({
                            "cluster_id": cid,
                            "label": cdef["label"],
                            "old_avg": old_avg,
                            "new_avg": new_avg,
                            "pct_change": pct,
                            "members": cdef["members"],
                        })
                else:
                    ckey = f"dbscan_{run_id}_{idx}_{cdef['fallback_key']}"
                    cur.execute(
                        """
                        INSERT INTO cluster (cluster_key, label, method, min_price, max_price, avg_price, agent_id, updated_at)
                        VALUES (%s, %s, 'dbscan', %s, %s, %s, %s, %s)
                        RETURNING id
                        """,
                        (ckey, cdef["label"], cdef["min_price"], cdef["max_price"], cdef["avg_price"], cdef["agent_id"], now),
                    )
                    cid = cur.fetchone()["id"]
                    change_events.append((
                        cid,
                        cdef["label"],
                        "created",
                        f"New cluster created with {len(cdef['members'])} SKU-locations (avg Rs.{cdef['avg_price']:.0f})",
                    ))

                # Collect members & detect member_moved
                for m in cdef["members"]:
                    mkey = (m["sku_id"], m["location_id"])
                    old_cid = prev_member_to_cluster.get(mkey)
                    member_insert_vals.append((cid, m["sku_id"], m["location_id"], run_id))
                    if old_cid is not None and old_cid != cid:
                        change_events.append((
                            cid,
                            cdef["label"],
                            "member_moved",
                            f"{m['sku_name']} ({m['district']}) moved from cluster #{old_cid} to #{cid}",
                        ))

            if member_insert_vals:
                execute_values(
                    cur,
                    "INSERT INTO cluster_member (cluster_id, sku_id, location_id, since_run_id) VALUES %s",
                    member_insert_vals,
                )

            if change_events:
                execute_values(
                    cur,
                    "INSERT INTO cluster_change_log (run_id, cluster_id, cluster_label, change_type, details, created_at) VALUES %s",
                    [(run_id, cid, clabel, ctype, details, now) for cid, clabel, ctype, details in change_events],
                )

            # 8. Sync retailer_cluster for onboarded retailers by district (+ subscribed categories in context_json)
            cur.execute("SELECT id, district, context_json FROM retailer WHERE district IS NOT NULL")
            retailers = cur.fetchall()
            cur.execute(
                """
                SELECT DISTINCT cm.cluster_id, l.district, p.category
                FROM cluster_member cm
                JOIN location l ON l.id = cm.location_id
                JOIN product p ON p.id = cm.sku_id
                """
            )
            cluster_dist_cat = cur.fetchall()
            dist_cat_to_cids: dict[tuple[str, str], set[int]] = defaultdict(set)
            dist_to_cids: dict[str, set[int]] = defaultdict(set)
            for row in cluster_dist_cat:
                dist_cat_to_cids[(row["district"], row["category"])].add(row["cluster_id"])
                dist_to_cids[row["district"]].add(row["cluster_id"])

            import json
            rc_vals = []
            for ret in retailers:
                ctx = {}
                try:
                    ctx = json.loads(ret["context_json"] or "{}")
                except Exception:
                    ctx = {}
                cats = ctx.get("categories")
                if cats and isinstance(cats, list):
                    target_cids = set()
                    for cat in cats:
                        target_cids |= dist_cat_to_cids.get((ret["district"], cat), set())
                else:
                    target_cids = dist_to_cids.get(ret["district"], set())

                for tcid in target_cids:
                    rc_vals.append((ret["id"], tcid))

            cur.execute("DELETE FROM retailer_cluster WHERE retailer_id IN (SELECT id FROM retailer WHERE district IS NOT NULL)")
            if rc_vals:
                execute_values(
                    cur,
                    "INSERT INTO retailer_cluster (retailer_id, cluster_id) VALUES %s ON CONFLICT DO NOTHING",
                    rc_vals,
                )

            return {
                "clusters": len(assigned_clusters),
                "changes": len(change_events),
                "alert_candidates": alert_candidates,
            }
