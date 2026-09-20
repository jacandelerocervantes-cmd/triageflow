"use client";

import { AppShell } from "@/components/app-shell/AppShell";

export default function SettingsPage() {
  return <AppShell crumb="Voice settings"><section className="settings-page panel"><span className="eyebrow">Voice preferences</span><h1>Voice settings</h1><p>These controls prepare the demo experience. Credentials and provider settings remain server-side.</p><div className="settings-fields"><label>Language<select defaultValue="en"><option value="en">English</option><option value="es">Español</option><option value="de">Deutsch</option></select></label><label>Input mode<select defaultValue="voice"><option value="voice">Voice first</option><option value="manual">Manual first</option></select></label><label>Audio output<select defaultValue="enabled"><option value="enabled">Enabled when available</option><option value="muted">Muted</option></select></label></div><button className="button primary" type="button">Save demo preferences</button></section></AppShell>;
}
