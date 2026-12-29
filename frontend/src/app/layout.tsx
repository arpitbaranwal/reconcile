import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";
import { AppHeader } from "@/components/AppHeader";

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  variable: "--font-jetbrains-mono",
  subsets: ["latin"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "Reconcile — SEC Presentation Verification",
  description:
    "Institutional multimodal verification of investor presentation claims against SEC EDGAR filings.",
};

const THEME_INIT_SCRIPT = `(function(){try{var t=localStorage.getItem("filingdiff_theme");if(t==="dark"){document.documentElement.classList.add("dark");}else{document.documentElement.classList.remove("dark");}}catch(e){}})();`;

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${inter.variable} ${jetbrainsMono.variable} h-full antialiased`}
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
      </head>
      <body className="min-h-full lg:h-screen flex flex-col lg:overflow-hidden bg-[var(--bg-workspace)] text-[var(--text-primary)]">
        <AppHeader />
        <div className="flex-1 flex flex-col min-h-0 lg:overflow-y-auto">{children}</div>
      </body>
    </html>
  );
}
