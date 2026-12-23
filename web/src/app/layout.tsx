import type { Metadata } from "next";
import { Overpass } from "next/font/google";
import "./globals.css";

// Overpass: an open font drawn from road-sign lettering.
const sign = Overpass({ subsets: ["latin"] });

export const metadata: Metadata = {
  title: "LAJU",
  description: "AI Bus Network Designer for Kelantan",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`h-full antialiased ${sign.className}`}>
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
