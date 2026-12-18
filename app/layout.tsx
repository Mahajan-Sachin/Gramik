import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Gramik | WhatsApp Price Clusters & Agent Console",
  description: "B2B Agri-Input Trading live price clustering, WhatsApp alerts, and human agent console",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="antialiased min-h-screen">{children}</body>
    </html>
  );
}
