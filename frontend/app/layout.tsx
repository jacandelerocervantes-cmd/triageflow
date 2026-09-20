import "./globals.css";
import { ClinicianSessionProvider } from "@/lib/auth/ClinicianSession";
export const metadata = { title: "TriageFlow", description: "Clinical decision support" };
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) { return <html lang="en"><body><ClinicianSessionProvider>{children}</ClinicianSessionProvider></body></html>; }
