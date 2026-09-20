"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

type Props = {
  open: boolean;
  close: () => void;
  onManualIntake: () => void;
  onSettings: () => void;
  manualActive: boolean;
  settingsOpen: boolean;
};

const routes = [
  { href: "/", icon: "◉", label: "Audio mode" },
  { href: "/queue", icon: "≡", label: "Full queue" },
];

export function Sidebar({ open, close, onManualIntake, onSettings, manualActive, settingsOpen }: Props) {
  const pathname = usePathname();
  const visibleRoutes = routes.filter((route) => route.href !== pathname && !(route.href === "/" && (manualActive || settingsOpen)));
  const showSettings = !settingsOpen && pathname !== "/settings" && pathname !== "/language";
  return <aside className={`sidebar ${open ? "open" : ""}`} aria-label="Primary navigation">
    <div className="sidebar-scroll"><nav className="sidebar-nav">
      <button className={`rail-link rail-new ${manualActive ? "audio-return" : ""}`} type="button" aria-label={manualActive ? "Audio mode" : "New manual intake"} onClick={onManualIntake}><span className="rail-icon">{manualActive ? "◉" : "+"}</span><b>{manualActive ? "Audio mode" : "New manual intake"}</b></button>
      {visibleRoutes.map((route) => <Link key={route.href} href={route.href} className="rail-link" onClick={close}>
        <span className="rail-icon" aria-hidden="true">{route.icon}</span><b>{route.label}</b>
      </Link>)}
      {settingsOpen ? <button className="rail-link" type="button" aria-label="Audio mode" onClick={onSettings}><span className="rail-icon">◉</span><b>Audio mode</b></button> : showSettings && <button className="rail-button" type="button" aria-label="Voice and language settings" onClick={onSettings}><span className="rail-icon">⚙</span><b>Voice and language</b></button>}
    </nav></div>
  </aside>;
}
