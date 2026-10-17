import type { Metadata } from "next";
import "./globals.css";
import { Nav } from "@/components/nav";

export const metadata: Metadata = { title: "LabelLens", description: "Cited answers from FDA drug labels" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="flex h-dvh flex-col">
        <Nav />
        <main className="min-h-0 flex-1">{children}</main>
        <footer className="border-t border-border px-4 py-1.5 text-xs text-muted">Not medical advice. Research and education only.</footer>
      </body>
    </html>
  );
}
