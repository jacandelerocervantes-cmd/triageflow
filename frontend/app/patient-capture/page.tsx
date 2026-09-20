"use client";

import { useState } from "react";

function PatientCaptureShell({ children }: { children: React.ReactNode }) {
  return <main className="patient-shell"><header className="patient-topbar"><strong>TriageFlow</strong><span>Research information capture</span></header>{children}</main>;
}

export default function PatientCapture() {
  const [saved, setSaved] = useState(false);
  return <PatientCaptureShell><section className="capture"><div className="capture-heading"><p className="eyebrow">Research-only capture</p><h1>Share information for clinician review</h1><p>This form does not provide diagnosis, priority, treatment, or waiting-time advice.</p></div><p className="emergency">If symptoms feel severe or worsen, seek immediate help from onsite staff.</p>{saved ? <section className="panel confirmation-message"><h2>Draft confirmed</h2><p>Your information remains a local demo draft and is not connected to a clinical record.</p></section> : <form className="panel patient-form" onSubmit={(event) => { event.preventDefault(); setSaved(true); }}><label>What would you like the clinician to know?<textarea required placeholder="Describe your concern in your own words." /></label><label>When did this begin?<input required placeholder="For example: this morning" /></label><button className="button primary" type="submit">Confirm local draft</button><p className="field-helper">Demo capture is not connected to a clinical record.</p></form>}</section></PatientCaptureShell>;
}
