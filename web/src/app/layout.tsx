import type { Metadata } from "next";
import { Fraunces, IBM_Plex_Mono, Source_Sans_3 } from "next/font/google";
import "./globals.css";

const display = Fraunces({
  subsets: ["latin"],
  variable: "--font-display-loaded",
  weight: ["500", "600"],
});

const body = Source_Sans_3({
  subsets: ["latin"],
  variable: "--font-body-loaded",
  weight: ["400", "600", "700"],
});

const mono = IBM_Plex_Mono({
  subsets: ["latin"],
  variable: "--font-mono-loaded",
  weight: ["500", "600"],
});

export const metadata: Metadata = {
  title: "Predictive Analytics & Temporal Feature Engineering Workbench",
  description:
    "Leak-free temporal feature engineering, ablation, SHAP, and decision-threshold ROI across supply chain, churn, and healthcare.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning className={`${display.variable} ${body.variable} ${mono.variable}`}>
      <body style={{ fontFamily: "var(--font-body-loaded), var(--font-body)" }}>{children}</body>
    </html>
  );
}
