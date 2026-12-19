"use client";

import { useEffect, useState, useCallback, useRef } from "react";
import {
  Activity,
  Bell,
  CheckCircle2,
  Layers,
  MessageSquare,
  Mic,
  Play,
  RefreshCw,
  Send,
  ShoppingBag,
  Smartphone,
  Square,
  TrendingUp,
  UserCheck,
} from "lucide-react";

type Agent = { id: number; name: string; phone: string; active: boolean };
type ChatMsg = { id: number; direction: "inbound" | "outbound"; body: string; state: string; timestamp: string };
type ClusterSummary = { id: number; label: string; min_price: number; max_price: number; avg_price: number };
type ChatItem = {
  id: number;
  phone: string;
  shop_name: string | null;
  district: string | null;
  state: string;
  assigned_agent_id: number | null;
  agent_name: string | null;
  messages: ChatMsg[];
  clusters: ClusterSummary[];
};
type ClusterMember = {
  sku_id: number;
  sku_name: string;
  category: string;
  pack_size: number;
  unit: string;
  district: string;
  price: number;
};
type ClusterFull = ClusterSummary & {
  method: string;
  agent_name: string | null;
  updated_at?: string;
  pct_1h?: number;
  pct_4h?: number;
  vol_4h?: number;
  member_count: number;
  retailer_count: number;
  members: ClusterMember[];
};

const CLUSTER_CATEGORIES = ["Seeds", "Fertilisers", "Crop Protection", "Nutrition"] as const;
const CATEGORY_STYLES: Record<string, { border: string; headerBg: string; badge: string; title: string; pillActive: string }> = {
  Seeds: {
    border: "border-emerald-200 border-l-4 border-l-emerald-500",
    headerBg: "bg-emerald-50 border-emerald-200 text-emerald-900",
    badge: "bg-emerald-100 text-emerald-800",
    title: "text-emerald-950",
    pillActive: "bg-emerald-600 text-white border-emerald-600",
  },
  Fertilisers: {
    border: "border-amber-200 border-l-4 border-l-amber-500",
    headerBg: "bg-amber-50 border-amber-200 text-amber-900",
    badge: "bg-amber-100 text-amber-800",
    title: "text-amber-950",
    pillActive: "bg-amber-600 text-white border-amber-600",
  },
  "Crop Protection": {
    border: "border-rose-200 border-l-4 border-l-rose-500",
    headerBg: "bg-rose-50 border-rose-200 text-rose-900",
    badge: "bg-rose-100 text-rose-800",
    title: "text-rose-950",
    pillActive: "bg-rose-600 text-white border-rose-600",
  },
  Nutrition: {
    border: "border-sky-200 border-l-4 border-l-sky-500",
    headerBg: "bg-sky-50 border-sky-200 text-sky-900",
    badge: "bg-sky-100 text-sky-800",
    title: "text-sky-950",
    pillActive: "bg-sky-600 text-white border-sky-600",
  },
};
const CHANGE_BADGE: Record<string, string> = {
  created: "bg-emerald-100 text-emerald-800",
  range_changed: "bg-amber-100 text-amber-800",
  member_moved: "bg-sky-100 text-sky-800",
  removed: "bg-rose-100 text-rose-800",
};
function getClusterCategory(c: ClusterFull): string {
  const memCat = c.members?.[0]?.category;
  if (memCat && CATEGORY_STYLES[memCat]) return memCat;
  const matched = CLUSTER_CATEGORIES.find((cat) => c.label.startsWith(`${cat}:`));
  return matched || "Seeds";
}
function fmtStamp(iso?: string | null): string {
  if (!iso) return "Just now";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}
type ChangeLog = {
  id: number;
  run_id: number;
  cluster_label: string;
  change_type: string;
  details: string;
  created_at: string;
};
type TrendPt = { run_id: number; time_label: string; avg_price: number };
type OrderRow = {
  order_id: string;
  status: string;
  total: number;
  shop_name: string | null;
  district: string | null;
  items: string | null;
  created_at: string;
};
type AlertRow = {
  id: number;
  run_id: number;
  cluster_label: string;
  shop_name: string | null;
  old_avg: number;
  new_avg: number;
  pct_change: number;
  delivery_status: string;
  sent_at: string;
};

function TrendSparkline({ points }: { points: TrendPt[] }) {
  if (!points || points.length < 2) {
    return <div className="text-xs text-slate-400 py-3">Not enough history for trend</div>;
  }
  const vals = points.map((p) => Number(p.avg_price));
  const min = Math.min(...vals);
  const max = Math.max(...vals);
  const span = max - min || 1;
  const w = 260;
  const h = 56;
  const coords = vals
    .map((v, i) => {
      const x = (i / (vals.length - 1)) * w;
      const y = h - 6 - ((v - min) / span) * (h - 12);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-14 overflow-visible">
        <polyline fill="none" stroke="#15803d" strokeWidth="2.2" points={coords} />
      </svg>
      <div className="flex justify-between text-[11px] text-slate-500 mt-1">
        <span>{points[0].time_label} (Rs.{min.toFixed(0)})</span>
        <span>Latest: Rs.{vals[vals.length - 1].toFixed(0)}</span>
      </div>
    </div>
  );
}

export default function GramikConsole() {
  const [tab, setTab] = useState<"inbox" | "clusters" | "orders" | "whatsapp">("inbox");
  const [simPhone, setSimPhone] = useState("+918168959421");
  const [simInput, setSimInput] = useState("");
  const [simSending, setSimSending] = useState(false);
  const [recording, setRecording] = useState(false);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const sendLockRef = useRef(false);
  const lastSendAtRef = useRef(0);
  const [agents, setAgents] = useState<Agent[]>([]);
  const [selectedAgentId, setSelectedAgentId] = useState<number | "all">("all");
  const [chats, setChats] = useState<ChatItem[]>([]);
  const [selectedChatId, setSelectedChatId] = useState<number | null>(null);
  const [replyText, setReplyText] = useState("");
  const [sendingReply, setSendingReply] = useState(false);

  const [clusters, setClusters] = useState<ClusterFull[]>([]);
  const [clusterCatFilter, setClusterCatFilter] = useState<string>("All");
  const [changes, setChanges] = useState<ChangeLog[]>([]);
  const [orders, setOrders] = useState<OrderRow[]>([]);
  const [alerts, setAlerts] = useState<AlertRow[]>([]);
  const [trendMap, setTrendMap] = useState<Record<number, TrendPt[]>>({});
  const [health, setHealth] = useState<{ products: number; clusters: number; retailers: number; price_runs: number } | null>(null);

  const [shockCat, setShockCat] = useState("Fertilisers");
  const [runningJob, setRunningJob] = useState(false);
  const [jobBanner, setJobBanner] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    const startedAt = Date.now();
    try {
      const agQuery = selectedAgentId === "all" ? "" : `?agent_id=${selectedAgentId}`;
      const [hRes, iRes, cRes, chRes, oRes, aRes] = await Promise.all([
        fetch("/api/health"),
        fetch(`/api/agent/inbox${agQuery}`),
        fetch("/api/clusters"),
        fetch("/api/cluster-changes?limit=30"),
        fetch("/api/orders?limit=25"),
        fetch("/api/alerts?limit=25"),
      ]);
      if (hRes.ok) setHealth(await hRes.json());
      if (iRes.ok) {
        const data = await iRes.json();
        setAgents(data.agents || []);
        if (!sendLockRef.current && startedAt > lastSendAtRef.current) {
          setChats(data.chats || []);
        }
        if (!selectedChatId && data.chats?.length) {
          setSelectedChatId(data.chats[0].id);
        }
      }
      if (cRes.ok) setClusters((await cRes.json()).clusters || []);
      if (chRes.ok) setChanges((await chRes.json()).changes || []);
      if (oRes.ok) setOrders((await oRes.json()).orders || []);
      if (aRes.ok) setAlerts((await aRes.json()).alerts || []);
    } catch {
      // ignore transient poll error
    }
  }, [selectedAgentId, selectedChatId]);

  useEffect(() => {
    loadAll();
    const t = setInterval(() => {
      if (!sendLockRef.current) loadAll();
    }, 30000);
    return () => clearInterval(t);
  }, [loadAll]);

  const activeChat = chats.find((c) => c.id === selectedChatId) || chats[0] || null;

  useEffect(() => {
    const cid = activeChat?.clusters?.[0]?.id;
    if (cid && !trendMap[cid]) {
      fetch(`/api/clusters/${cid}/trend`)
        .then((r) => r.json())
        .then((d) => setTrendMap((prev) => ({ ...prev, [cid]: d.trend || [] })))
        .catch(() => {});
    }
  }, [activeChat, trendMap]);

  async function handleTriggerRun() {
    setRunningJob(true);
    setJobBanner(null);
    try {
      const r = await fetch("/api/price-runs/trigger", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ shock_category: shockCat, shock_pct: -0.05, volatility: 0.02 }),
      });
      const data = await r.json();
      setJobBanner(
        `Run #${data.price_run.run_id}: ${data.price_run.rows_changed} prices changed, ${data.clustering.clusters} DBSCAN clusters, ${data.clustering.changes} cluster changes, ${data.alerts.alerts_logged} alerts logged (${data.alerts.twilio_sent} sent on WhatsApp).`
      );
      setTrendMap({});
      await loadAll();
    } finally {
      setRunningJob(false);
    }
  }

  async function handleSendReply(e: React.FormEvent) {
    e.preventDefault();
    if (!activeChat || !replyText.trim()) return;
    setSendingReply(true);
    try {
      const aid = activeChat.assigned_agent_id || (selectedAgentId !== "all" ? selectedAgentId : agents[0]?.id || 1);
      await fetch("/api/agent/reply", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ retailer_id: activeChat.id, agent_id: aid, body: replyText }),
      });
      setReplyText("");
      await loadAll();
    } finally {
      setSendingReply(false);
    }
  }

  async function handleResolve(retailerId: number) {
    await fetch("/api/agent/resolve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ retailer_id: retailerId }),
    });
    await loadAll();
  }

  async function handleSimReset() {
    sendLockRef.current = true;
    lastSendAtRef.current = Date.now();
    try {
      await fetch("/api/retailers/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ phone: simPhone }),
      });
      setChats((prev) => prev.filter((c) => c.phone !== simPhone));
    } finally {
      sendLockRef.current = false;
      loadAll();
    }
  }

  async function handleSimSend(e: React.FormEvent) {
    e.preventDefault();
    const msg = simInput.trim();
    if (!msg) return;
    setSimInput("");
    setSimSending(true);
    sendLockRef.current = true;
    lastSendAtRef.current = Date.now();
    const nowIso = new Date().toISOString();
    setChats((prev) => {
      const idx = prev.findIndex((c) => c.phone === simPhone);
      const userMsg: ChatMsg = { id: Date.now(), direction: "inbound", body: msg, state: "IDLE", timestamp: nowIso };
      if (idx === -1) {
        return [{ id: -1, phone: simPhone, shop_name: null, district: "UP", state: "ONBOARD_LANG", assigned_agent_id: null, agent_name: null, messages: [userMsg], clusters: [] }, ...prev];
      }
      return prev.map((c, i) => (i === idx ? { ...c, messages: [...c.messages, userMsg] } : c));
    });
    try {
      const res = await fetch("/api/webhook/whatsapp", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ from: simPhone, body: msg }),
      });
      const data = await res.json();
      if (data?.reply) {
        const botMsg: ChatMsg = { id: Date.now() + 1, direction: "outbound", body: data.reply, state: data.state || "IDLE", timestamp: new Date().toISOString() };
        setChats((prev) => prev.map((c) => (c.phone === simPhone ? { ...c, messages: [...c.messages, botMsg] } : c)));
      }
    } finally {
      lastSendAtRef.current = Date.now();
      sendLockRef.current = false;
      setSimSending(false);
    }
  }

  async function toggleVoiceRecord() {
    if (recording && mediaRecorderRef.current) {
      mediaRecorderRef.current.stop();
      setRecording(false);
      return;
    }
    if (simSending) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      audioChunksRef.current = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) audioChunksRef.current.push(ev.data);
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(audioChunksRef.current, { type: recorder.mimeType || "audio/webm" });
        if (blob.size < 200) return;
        setSimSending(true);
        sendLockRef.current = true;
        try {
          const fd = new FormData();
          fd.append("from", simPhone);
          fd.append("audio", blob, "voice.webm");
          const res = await fetch("/api/webhook/whatsapp-voice", { method: "POST", body: fd });
          const data = await res.json();
          const nowIso = new Date().toISOString();
          const transcript = data?.transcript ? `🎤 ${data.transcript}` : "🎤 [Voice note]";
          setChats((prev) => {
            const idx = prev.findIndex((c) => c.phone === simPhone);
            const inMsg: ChatMsg = { id: Date.now(), direction: "inbound", body: transcript, state: data?.state || "IDLE", timestamp: nowIso };
            const outMsgs: ChatMsg[] = data?.reply
              ? [inMsg, { id: Date.now() + 1, direction: "outbound", body: data.reply, state: data.state || "IDLE", timestamp: new Date().toISOString() }]
              : [inMsg];
            if (idx === -1) {
              return [{ id: -1, phone: simPhone, shop_name: null, district: "UP", state: data?.state || "ONBOARDING", assigned_agent_id: null, agent_name: null, messages: outMsgs, clusters: [] }, ...prev];
            }
            return prev.map((c, i) => (i === idx ? { ...c, messages: [...c.messages, ...outMsgs] } : c));
          });
        } finally {
          lastSendAtRef.current = Date.now();
          sendLockRef.current = false;
          setSimSending(false);
        }
      };
      mediaRecorderRef.current = recorder;
      recorder.start();
      setRecording(true);
    } catch {
      alert("Microphone permission denied or unavailable.");
    }
  }

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Bar */}
      <header className="bg-emerald-900 text-white px-6 py-3.5 flex flex-wrap items-center justify-between gap-4 shadow">
        <div>
          <h1 className="text-lg font-bold tracking-tight flex items-center gap-2">
            <Layers className="w-5 h-5 text-emerald-300" />
            Gramik · WhatsApp Price Clusters &amp; Agent Console
          </h1>
          <p className="text-xs text-emerald-200">
            {health
              ? `${health.products} SKUs · 4 UP Districts · ${health.retailers} Retailers · ${health.clusters} DBSCAN Clusters · ${health.price_runs} Price Runs`
              : "Connecting to Neon Postgres..."}
          </p>
        </div>

        <div className="flex items-center gap-3 flex-wrap">
          <div className="flex items-center gap-1.5 bg-emerald-800 px-2.5 py-1.5 rounded text-xs">
            <span className="text-emerald-200">Shock:</span>
            <select
              value={shockCat}
              onChange={(e) => setShockCat(e.target.value)}
              className="bg-emerald-950 text-white rounded px-1.5 py-0.5 text-xs outline-none"
            >
              <option value="Fertilisers">Fertilisers (-5%)</option>
              <option value="Seeds">Seeds (-5%)</option>
              <option value="Crop Protection">Crop Protection (-5%)</option>
              <option value="Nutrition">Nutrition (-5%)</option>
            </select>
          </div>

          <button
            onClick={handleTriggerRun}
            disabled={runningJob}
            className="bg-amber-400 hover:bg-amber-300 text-slate-950 font-semibold text-xs px-3.5 py-2 rounded flex items-center gap-1.5 cursor-pointer disabled:opacity-60"
          >
            {runningJob ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            {runningJob ? "Running Feed + DBSCAN..." : "Run Hourly Price Feed"}
          </button>
        </div>
      </header>

      {jobBanner && (
        <div className="bg-emerald-50 border-b border-emerald-200 text-emerald-900 px-6 py-2 text-xs font-medium flex justify-between items-center">
          <span>{jobBanner}</span>
          <button onClick={() => setJobBanner(null)} className="text-emerald-700 underline cursor-pointer">
            Dismiss
          </button>
        </div>
      )}

      {/* Navigation Tabs */}
      <nav className="bg-white border-b border-slate-200 px-6 flex items-center justify-between flex-wrap gap-2">
        <div className="flex gap-6">
          <button
            onClick={() => setTab("inbox")}
            className={`py-3 text-sm font-medium border-b-2 flex items-center gap-1.5 cursor-pointer ${
              tab === "inbox" ? "border-emerald-700 text-emerald-800" : "border-transparent text-slate-500 hover:text-slate-800"
            }`}
          >
            <MessageSquare className="w-4 h-4" />
            Agent Inbox ({chats.filter((c) => c.state === "AGENT_HANDOVER").length} waiting)
          </button>
          <button
            onClick={() => setTab("clusters")}
            className={`py-3 text-sm font-medium border-b-2 flex items-center gap-1.5 cursor-pointer ${
              tab === "clusters" ? "border-emerald-700 text-emerald-800" : "border-transparent text-slate-500 hover:text-slate-800"
            }`}
          >
            <Activity className="w-4 h-4" />
            Live Clusters &amp; Change Log ({clusters.length})
          </button>
          <button
            onClick={() => setTab("orders")}
            className={`py-3 text-sm font-medium border-b-2 flex items-center gap-1.5 cursor-pointer ${
              tab === "orders" ? "border-emerald-700 text-emerald-800" : "border-transparent text-slate-500 hover:text-slate-800"
            }`}
          >
            <ShoppingBag className="w-4 h-4" />
            Orders &amp; Alert Log ({orders.length})
          </button>
          <button
            onClick={() => setTab("whatsapp")}
            className={`py-3 text-sm font-medium border-b-2 flex items-center gap-1.5 cursor-pointer ${
              tab === "whatsapp" ? "border-emerald-700 text-emerald-800" : "border-transparent text-slate-500 hover:text-slate-800"
            }`}
          >
            <Smartphone className="w-4 h-4" />
            Retailer WhatsApp
          </button>
        </div>

        {tab === "inbox" && (
          <div className="flex items-center gap-2 py-2 text-xs">
            <UserCheck className="w-4 h-4 text-slate-500" />
            <span className="text-slate-600">Agent View:</span>
            <select
              value={selectedAgentId}
              onChange={(e) => setSelectedAgentId(e.target.value === "all" ? "all" : Number(e.target.value))}
              className="border border-slate-300 rounded px-2 py-1 text-xs bg-white"
            >
              <option value="all">All Agents</option>
              {agents.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.name}
                </option>
              ))}
            </select>
          </div>
        )}
      </nav>

      {/* Main Content */}
      <main className="flex-1 p-6 max-w-7xl w-full mx-auto">
        {tab === "inbox" && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 h-[calc(100vh-185px)] min-h-[520px]">
            {/* Queue List */}
            <div className="lg:col-span-3 bg-white border border-slate-200 rounded-lg overflow-y-auto">
              <div className="p-3 border-b border-slate-100 font-semibold text-xs text-slate-500 uppercase">
                Retailer Queue
              </div>
              {chats.length === 0 && (
                <div className="p-6 text-center text-xs text-slate-400">
                  No active WhatsApp chats yet. Send a message on WhatsApp to start!
                </div>
              )}
              {chats.map((ch) => {
                const isWaiting = ch.state === "AGENT_HANDOVER";
                const active = activeChat?.id === ch.id;
                const lastMsg = ch.messages?.[ch.messages.length - 1];
                return (
                  <button
                    key={ch.id}
                    onClick={() => setSelectedChatId(ch.id)}
                    className={`w-full text-left p-3 border-b border-slate-100 hover:bg-slate-50 cursor-pointer ${
                      active ? "bg-emerald-50 border-l-4 border-l-emerald-700" : ""
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="font-semibold text-sm text-slate-900 truncate">
                        {ch.shop_name || ch.phone}
                      </span>
                      {isWaiting && (
                        <span className="bg-rose-100 text-rose-700 text-[10px] font-bold px-1.5 py-0.5 rounded">
                          WAITING
                        </span>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-500 mt-0.5">
                      {ch.district || "UP"} · {ch.agent_name || "Unassigned"}
                    </div>
                    {lastMsg && (
                      <div className="text-xs text-slate-600 truncate mt-1">{lastMsg.body}</div>
                    )}
                  </button>
                );
              })}
            </div>

            {/* Chat Thread */}
            <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg flex flex-col overflow-hidden">
              {activeChat ? (
                <>
                  <div className="p-3.5 border-b border-slate-200 flex items-center justify-between bg-slate-50">
                    <div>
                      <div className="font-semibold text-sm">{activeChat.shop_name || activeChat.phone}</div>
                      <div className="text-xs text-slate-500">
                        {activeChat.phone} · {activeChat.district || "UP"} · State: {activeChat.state}
                      </div>
                    </div>
                    {activeChat.state === "AGENT_HANDOVER" && (
                      <button
                        onClick={() => handleResolve(activeChat.id)}
                        className="text-xs bg-emerald-100 text-emerald-800 hover:bg-emerald-200 px-2.5 py-1 rounded font-medium flex items-center gap-1 cursor-pointer"
                      >
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        Back to Bot
                      </button>
                    )}
                  </div>

                  <div className="flex-1 overflow-y-auto p-4 space-y-2.5 bg-[#efeae2]">
                    {activeChat.messages.map((m) => (
                      <div
                        key={m.id}
                        className={`max-w-[82%] rounded-lg px-3 py-2 text-xs whitespace-pre-wrap shadow-sm ${
                          m.direction === "inbound"
                            ? "bg-white text-slate-900 mr-auto"
                            : "bg-emerald-100 text-slate-900 ml-auto"
                        }`}
                      >
                        <div>{m.body}</div>
                        <div className="text-[10px] text-slate-400 mt-1 text-right">
                          {new Date(m.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
                        </div>
                      </div>
                    ))}
                  </div>

                  <form onSubmit={handleSendReply} className="p-3 border-t border-slate-200 flex gap-2 bg-white">
                    <input
                      value={replyText}
                      onChange={(e) => setReplyText(e.target.value)}
                      placeholder="Reply to retailer on WhatsApp..."
                      className="flex-1 border border-slate-300 rounded px-3 py-2 text-sm outline-none focus:border-emerald-600"
                    />
                    <button
                      type="submit"
                      disabled={sendingReply || !replyText.trim()}
                      className="bg-emerald-700 hover:bg-emerald-800 text-white px-4 py-2 rounded text-sm font-medium flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                    >
                      <Send className="w-4 h-4" />
                      Send
                    </button>
                  </form>
                </>
              ) : (
                <div className="flex-1 flex items-center justify-center text-sm text-slate-400">
                  Select a retailer chat from the left queue
                </div>
              )}
            </div>

            {/* Live Cluster Prices & 24h Trend */}
            <div className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-4 overflow-y-auto">
              <h2 className="font-semibold text-sm flex items-center gap-1.5 text-slate-800 mb-3">
                <TrendingUp className="w-4 h-4 text-emerald-700" />
                Retailer&apos;s Live Clusters &amp; 24h Trend
              </h2>
              {activeChat?.clusters?.length ? (
                <div className="space-y-3">
                  {activeChat.clusters.map((cl) => (
                    <div key={cl.id} className="border border-slate-200 rounded-lg p-3 bg-slate-50">
                      <div className="font-medium text-xs text-slate-900">{cl.label}</div>
                      <div className="flex gap-3 text-xs text-slate-600 mt-1.5">
                        <span>Min: Rs.{cl.min_price.toFixed(0)}</span>
                        <span>Avg: Rs.{cl.avg_price.toFixed(0)}</span>
                        <span>Max: Rs.{cl.max_price.toFixed(0)}</span>
                      </div>
                      {trendMap[cl.id] && (
                        <div className="mt-2 pt-2 border-t border-slate-200">
                          <TrendSparkline points={trendMap[cl.id]} />
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              ) : (
                <div className="text-xs text-slate-400">
                  No linked clusters yet for this retailer.
                </div>
              )}
            </div>
          </div>
        )}

        {tab === "clusters" && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-8 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="font-semibold text-sm text-slate-800">
                    DBSCAN Price Clusters ({clusters.length})
                  </h2>
                  <p className="text-[11px] text-slate-500">
                    Last Price Run:{" "}
                    <strong>
                      {changes[0] ? `Run #${changes[0].run_id} · ${fmtStamp(changes[0].created_at)}` : clusters[0]?.updated_at ? fmtStamp(clusters[0].updated_at) : "Seeded"}
                    </strong>
                  </p>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  <button
                    onClick={() => setClusterCatFilter("All")}
                    className={`px-2.5 py-1 rounded-full text-xs font-medium border cursor-pointer ${
                      clusterCatFilter === "All"
                        ? "bg-slate-800 text-white border-slate-800"
                        : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                    }`}
                  >
                    All ({clusters.length})
                  </button>
                  {CLUSTER_CATEGORIES.map((cat) => {
                    const cnt = clusters.filter((c) => getClusterCategory(c) === cat).length;
                    const st = CATEGORY_STYLES[cat];
                    const active = clusterCatFilter === cat;
                    return (
                      <button
                        key={cat}
                        onClick={() => setClusterCatFilter(cat)}
                        className={`px-2.5 py-1 rounded-full text-xs font-medium border cursor-pointer ${
                          active ? st.pillActive : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                        }`}
                      >
                        {cat} ({cnt})
                      </button>
                    );
                  })}
                </div>
              </div>

              {CLUSTER_CATEGORIES.filter((cat) => clusterCatFilter === "All" || clusterCatFilter === cat).map((cat) => {
                const catClusters = clusters.filter((c) => getClusterCategory(c) === cat);
                if (catClusters.length === 0) return null;
                const st = CATEGORY_STYLES[cat];
                return (
                  <div key={cat} className="space-y-2.5">
                    <div className={`px-3 py-1.5 rounded-md border text-xs font-semibold flex items-center justify-between ${st.headerBg}`}>
                      <span>{cat}</span>
                      <span>{catClusters.length} clusters</span>
                    </div>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      {catClusters.map((c) => (
                        <div key={c.id} className={`bg-white border rounded-lg p-3.5 shadow-xs ${st.border}`}>
                          <div className="flex justify-between items-start gap-2">
                            <div className={`font-semibold text-xs ${st.title}`}>{c.label}</div>
                            <span className={`text-[10px] px-1.5 py-0.5 rounded font-medium shrink-0 ${st.badge}`}>
                              {cat}
                            </span>
                          </div>
                          <div className="text-xs text-slate-600 mt-1.5 flex flex-wrap gap-x-3 gap-y-1">
                            <span>Avg: <strong>Rs.{c.avg_price.toFixed(0)}</strong></span>
                            <span>Range: Rs.{c.min_price.toFixed(0)}-{c.max_price.toFixed(0)}</span>
                            <span>Agent: <strong>{c.agent_name}</strong></span>
                            <span>{c.retailer_count} retailers</span>
                          </div>
                          <div className="text-[11px] text-slate-500 mt-1.5 flex flex-wrap items-center gap-2">
                            <span className="bg-slate-100 px-1.5 py-0.5 rounded font-medium">
                              1h:{" "}
                              <strong className={(c.pct_1h ?? 0) >= 0 ? "text-emerald-700" : "text-rose-700"}>
                                {(c.pct_1h ?? 0) >= 0 ? "+" : ""}
                                {(c.pct_1h ?? 0).toFixed(2)}%
                              </strong>
                            </span>
                            <span className="bg-slate-100 px-1.5 py-0.5 rounded font-medium">
                              4h:{" "}
                              <strong className={(c.pct_4h ?? 0) >= 0 ? "text-emerald-700" : "text-rose-700"}>
                                {(c.pct_4h ?? 0) >= 0 ? "+" : ""}
                                {(c.pct_4h ?? 0).toFixed(2)}%
                              </strong>
                            </span>
                            <span className="bg-slate-100 px-1.5 py-0.5 rounded font-medium text-slate-700">
                              4h Vol: <strong>{(c.vol_4h ?? 0).toFixed(2)}%</strong>
                            </span>
                          </div>
                          <div className="text-[10px] text-slate-400 mt-1">
                            Updated: {fmtStamp(c.updated_at)} · {c.method.toUpperCase()}
                          </div>
                          <div className="mt-2 border-t border-slate-100 pt-2 space-y-1 max-h-28 overflow-y-auto">
                            {c.members.map((m) => (
                              <div key={`${m.sku_id}-${m.district}`} className="flex justify-between text-[11px] text-slate-600">
                                <span>{m.sku_name} ({m.district})</span>
                                <span className="font-medium text-slate-800">Rs.{m.price.toFixed(0)}</span>
                              </div>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>

            <div className="lg:col-span-4 space-y-3">
              <h2 className="font-semibold text-sm text-slate-700">Cluster Change Log</h2>
              <div className="bg-white border border-slate-200 rounded-lg divide-y divide-slate-100 max-h-[680px] overflow-y-auto">
                {changes.map((ch) => (
                  <div key={ch.id} className="p-3 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className={`font-semibold uppercase text-[10px] px-1.5 py-0.5 rounded ${CHANGE_BADGE[ch.change_type] || "bg-slate-100 text-slate-700"}`}>
                        {ch.change_type}
                      </span>
                      <span className="text-[11px] text-slate-400">
                        Run #{ch.run_id} · {fmtStamp(ch.created_at)}
                      </span>
                    </div>
                    <div className="font-medium text-slate-800 mt-1">{ch.cluster_label}</div>
                    <div className="text-slate-600 mt-0.5">{ch.details}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {tab === "orders" && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <h2 className="font-semibold text-sm text-slate-800 mb-3 flex items-center gap-1.5">
                <ShoppingBag className="w-4 h-4 text-emerald-700" /> Recent WhatsApp Orders
              </h2>
              <div className="divide-y divide-slate-100">
                {orders.length === 0 && <div className="text-xs text-slate-400 py-4">No orders placed yet.</div>}
                {orders.map((o) => (
                  <div key={o.order_id} className="py-2.5 text-xs flex justify-between items-center">
                    <div>
                      <div className="font-semibold text-slate-900">
                        #{o.order_id} · {o.shop_name || "Retailer"} ({o.district})
                      </div>
                      <div className="text-slate-600">{o.items}</div>
                    </div>
                    <div className="text-right">
                      <div className="font-bold text-emerald-800">Rs.{o.total.toLocaleString()}</div>
                      <div className="text-[10px] uppercase text-slate-500">{o.status}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <h2 className="font-semibold text-sm text-slate-800 mb-3 flex items-center gap-1.5">
                <Bell className="w-4 h-4 text-amber-600" /> Cluster Price Alert Log (Anti-Spam)
              </h2>
              <div className="divide-y divide-slate-100 max-h-[520px] overflow-y-auto">
                {alerts.length === 0 && (
                  <div className="text-xs text-slate-400 py-4">
                    Click &quot;Run Hourly Price Feed&quot; above to trigger cluster price alerts!
                  </div>
                )}
                {alerts.map((a) => (
                  <div key={a.id} className="py-2.5 text-xs">
                    <div className="flex justify-between">
                      <span className="font-semibold text-slate-900">{a.shop_name}</span>
                      <span className="text-[10px] bg-amber-100 text-amber-800 px-1.5 py-0.5 rounded">
                        {a.delivery_status}
                      </span>
                    </div>
                    <div className="text-slate-600 mt-0.5">
                      {a.cluster_label} ({a.pct_change > 0 ? "+" : ""}{a.pct_change.toFixed(1)}%)
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {tab === "whatsapp" && (
          <div className="max-w-md mx-auto bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden flex flex-col h-[calc(100vh-195px)] min-h-[520px]">
            <div className="bg-[#075e54] text-white px-4 py-3 flex items-center justify-between">
              <div>
                <div className="font-semibold text-sm">Gramik AgriTrade WhatsApp</div>
                <div className="text-[11px] text-emerald-200">Calls live /api/webhook/whatsapp</div>
              </div>
              <div className="flex items-center gap-1.5">
                <input
                  value={simPhone}
                  onChange={(e) => setSimPhone(e.target.value)}
                  className="bg-[#064e46] text-white text-xs px-2 py-1 rounded w-28 outline-none"
                  title="Retailer Phone"
                />
                <button
                  type="button"
                  onClick={handleSimReset}
                  className="bg-rose-600 hover:bg-rose-500 text-white text-[11px] px-2 py-1 rounded font-medium cursor-pointer"
                  title="Reset this chat"
                >
                  Reset
                </button>
              </div>
            </div>

            <div className="flex-1 overflow-y-auto p-4 space-y-2.5 bg-[#efeae2]">
              {(chats.find((c) => c.phone === simPhone)?.messages || []).length === 0 && (
                <div className="text-center text-xs text-slate-500 bg-white/80 rounded p-3">
                  Type <strong>Namaste</strong> below to start Annexure A onboarding!
                </div>
              )}
              {(chats.find((c) => c.phone === simPhone)?.messages || []).map((m) => (
                <div
                  key={m.id}
                  className={`max-w-[85%] rounded-lg px-3 py-2 text-xs whitespace-pre-wrap shadow-xs ${
                    m.direction === "inbound"
                      ? "bg-[#d9fdd3] text-slate-900 ml-auto"
                      : "bg-white text-slate-900 mr-auto"
                  }`}
                >
                  <div>{m.body}</div>
                  <div className="text-[10px] text-slate-400 mt-1 text-right">
                    {new Date(m.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
                  </div>
                </div>
              ))}
            </div>

            <form onSubmit={handleSimSend} className="p-2.5 bg-[#f0f2f5] flex gap-2 items-center">
              <button
                type="button"
                onClick={toggleVoiceRecord}
                disabled={simSending && !recording}
                title={recording ? "Stop & send voice note" : "Record voice note (Whisper STT)"}
                className={`p-2 rounded-full text-white cursor-pointer disabled:opacity-50 ${
                  recording ? "bg-rose-600 animate-pulse" : "bg-emerald-700 hover:bg-emerald-800"
                }`}
              >
                {recording ? <Square className="w-4 h-4" /> : <Mic className="w-4 h-4" />}
              </button>
              <input
                value={simInput}
                onChange={(e) => setSimInput(e.target.value)}
                placeholder={recording ? "Recording voice... click stop to send" : "Type WhatsApp message (e.g. Namaste, DAP ka rate)..."}
                className="flex-1 bg-white border border-slate-200 rounded-full px-3.5 py-2 text-xs outline-none"
              />
              <button
                type="submit"
                disabled={simSending || !simInput.trim()}
                className="bg-[#075e54] hover:bg-[#064e46] text-white px-4 py-2 rounded-full text-xs font-medium cursor-pointer disabled:opacity-50"
              >
                {simSending ? "..." : "Send"}
              </button>
            </form>
          </div>
        )}
      </main>
    </div>
  );
}
