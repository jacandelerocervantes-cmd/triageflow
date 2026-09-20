"use client";

import { useEffect, useRef, useState } from "react";

import { Sidebar } from "@/components/sidebar/Sidebar";
import { useClinicianSession } from "@/lib/auth/ClinicianSession";

export function AppShell({ children, crumb }: { children: React.ReactNode; crumb: string }) {
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [sessionOpen, setSessionOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [manualActive, setManualActive] = useState(false);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const { token, setToken } = useClinicianSession();

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.key !== "Escape") return;
      setDrawerOpen(false);
      setSessionOpen(false);
      setSettingsOpen(false);
      triggerRef.current?.focus();
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);
  useEffect(() => {
    function closeManual() { setManualActive(false); }
    window.addEventListener("triageflow:close-manual", closeManual);
    return () => window.removeEventListener("triageflow:close-manual", closeManual);
  }, []);
  function closeDrawer() { setDrawerOpen(false); triggerRef.current?.focus(); }

  return <div className="shell">
    <Sidebar open={drawerOpen} close={closeDrawer} manualActive={manualActive} settingsOpen={settingsOpen} onManualIntake={() => { window.dispatchEvent(new Event(manualActive ? "triageflow:close-manual" : "triageflow:open-manual")); setManualActive(!manualActive); }} onSettings={() => { window.dispatchEvent(new Event(settingsOpen ? "triageflow:close-settings" : "triageflow:open-settings")); setSettingsOpen(!settingsOpen); }} />
    <button className={`drawer-backdrop ${drawerOpen ? "visible" : ""}`} aria-label="Close navigation" onClick={closeDrawer} />
    <main><header className="topbar"><button ref={triggerRef} className="menu" aria-label="Open navigation" onClick={() => setDrawerOpen(true)}>☰</button><span>AI-Powered Clinical Triage Assistant</span><div className="topstatus"><button className="session-button" type="button" onClick={() => setSessionOpen(true)}>{token ? "Connected" : "Connect"}</button></div></header><div className="page">{children}</div></main>
    {sessionOpen && <div className="session-dialog" role="dialog" aria-modal="true" aria-label="Connect clinician session"><div><label>Clinician token<input value={token} onChange={(event) => setToken(event.target.value)} type="password" autoComplete="off" /></label><div className="dialog-actions"><button className="button secondary" type="button" onClick={() => setSessionOpen(false)}>Cancel</button><button className="button primary" type="button" onClick={() => setSessionOpen(false)}>Connect</button></div></div></div>}
  </div>;
}
