"use client";

import { AppShell } from "@/components/app-shell/AppShell";

export default function LanguagePage() {
  return <AppShell crumb="Patient language"><section className="settings-page panel"><span className="eyebrow">Patient communication</span><h1>Patient language</h1><div className="settings-fields"><label>Language<select defaultValue="en"><option value="en">English</option><option value="es">Español</option><option value="de">Deutsch</option></select></label></div><button className="button primary" type="button">Save language</button></section></AppShell>;
}
