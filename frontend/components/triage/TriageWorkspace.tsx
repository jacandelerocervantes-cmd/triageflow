"use client";

import { useEffect, useMemo, useRef, useState } from "react";

import { api } from "@/lib/api/client";
import { useClinicianSession } from "@/lib/auth/ClinicianSession";
import type { AssessmentRequest, QueueEntry, RiskAssessment } from "@/types/api";

type Form = { age: string; chiefComplaint: string; heartRate: string; systolicBp: string; diastolicBp: string; respiratoryRate: string; spo2: string; temperature: string; painScore: string; units: boolean };
const blank: Form = { age: "", chiefComplaint: "", heartRate: "", systolicBp: "", diastolicBp: "", respiratoryRate: "", spo2: "", temperature: "", painScore: "", units: false };

export function TriageWorkspace() {
  const { token } = useClinicianSession();
  const [manualOpen, setManualOpen] = useState(false);
  const [settingsView, setSettingsView] = useState(false);
  const [form, setForm] = useState(blank);
  const [queue, setQueue] = useState<QueueEntry[]>([]);
  const [result, setResult] = useState<RiskAssessment>();
  const [voiceActivity, setVoiceActivity] = useState<"idle" | "listening" | "speaking">("idle");
  const manualRef = useRef<HTMLElement>(null);
  const complete = useMemo(() => [form.age, form.chiefComplaint, form.heartRate, form.systolicBp, form.diastolicBp, form.respiratoryRate, form.spo2, form.temperature, form.painScore].every(Boolean), [form]);

  useEffect(() => {
    if (!token) { setQueue([]); return; }
    void api.queue(token).then((response) => {
      if ("data" in response) {
        setQueue(
          response.data.queue
            .filter((entry) => entry.esi_level <= 2)
            .sort((left, right) => left.esi_level - right.esi_level)
            .slice(0, 3),
        );
      }
      else setQueue([]);
    });
  }, [token]);
  useEffect(() => {
    function openManual(event: Event) {
      const detail = event instanceof CustomEvent && typeof event.detail === "object" && event.detail !== null ? event.detail as { chiefComplaint?: unknown } : undefined;
      const chiefComplaint = detail?.chiefComplaint;
      if (typeof chiefComplaint === "string") setForm((current) => ({ ...current, chiefComplaint }));
      setManualOpen(true);
      window.setTimeout(() => manualRef.current?.focus(), 0);
    }
    window.addEventListener("triageflow:open-manual", openManual);
    return () => window.removeEventListener("triageflow:open-manual", openManual);
  }, []);
  useEffect(() => {
    function openSettings() { setSettingsView(true); }
    function closeSettings() { setSettingsView(false); }
    window.addEventListener("triageflow:open-settings", openSettings);
    window.addEventListener("triageflow:close-settings", closeSettings);
    return () => { window.removeEventListener("triageflow:open-settings", openSettings); window.removeEventListener("triageflow:close-settings", closeSettings); };
  }, []);
  useEffect(() => {
    function closeManual() { setManualOpen(false); }
    window.addEventListener("triageflow:close-manual", closeManual);
    return () => window.removeEventListener("triageflow:close-manual", closeManual);
  }, []);

  async function assess() {
    if (!token || !complete || !form.units) return;
    const body: AssessmentRequest = { age: Number(form.age), gender: "unknown", chief_complaint: form.chiefComplaint, heart_rate: Number(form.heartRate), systolic_bp: Number(form.systolicBp), diastolic_bp: Number(form.diastolicBp), respiratory_rate: Number(form.respiratoryRate), spo2: Number(form.spo2), temperature_c: Number(form.temperature), pain_score: Number(form.painScore), consciousness: "Alert", use_featherless: false, has_anticoagulation: false, has_head_trauma: false, has_copd: false, has_chf: false, is_immunosuppressed: false, is_pregnant: false, has_suicidal_ideation: false, on_supplemental_oxygen: false, has_hypercapnic_failure: false, fio2_fraction: 0.21, work_of_breathing: "Normal", behavior: "Alert", capillary_refill_seconds: 2 };
    const response = await api.assess(body, token);
    if ("data" in response) setResult(response.data);
  }
  const set = (field: keyof Form, value: string | boolean) => setForm((current) => ({ ...current, [field]: value }));

  if (settingsView) return <VoiceSettings onClose={() => { setSettingsView(false); window.dispatchEvent(new Event("triageflow:close-settings")); }} />;

  return <div className="voice-home">
    {manualOpen ? <section className="manual-workflow panel manual-replacement" ref={manualRef} tabIndex={-1}><header><div><span className="eyebrow">Manual intake</span><h2>Patient observations</h2></div><button className="text-button" onClick={() => setManualOpen(false)}>Voice view</button></header><div className="manual-fields"><NumberField label="Age" unit="years" value={form.age} onChange={(value) => set("age", value)} /><label className="wide-field">Presenting concern<textarea value={form.chiefComplaint} onChange={(event) => set("chiefComplaint", event.target.value)} /></label><NumberField label="Heart rate" unit="bpm" value={form.heartRate} onChange={(value) => set("heartRate", value)} /><NumberField label="Systolic BP" unit="mmHg" value={form.systolicBp} onChange={(value) => set("systolicBp", value)} /><NumberField label="Diastolic BP" unit="mmHg" value={form.diastolicBp} onChange={(value) => set("diastolicBp", value)} /><NumberField label="Respiratory rate" unit="/min" value={form.respiratoryRate} onChange={(value) => set("respiratoryRate", value)} /><NumberField label="SpO₂" unit="%" value={form.spo2} onChange={(value) => set("spo2", value)} /><NumberField label="Temperature" unit="°C" value={form.temperature} onChange={(value) => set("temperature", value)} /><NumberField label="Pain score" unit="/10" value={form.painScore} onChange={(value) => set("painScore", value)} /><label className="wide-field confirm-unit"><input type="checkbox" checked={form.units} onChange={(event) => set("units", event.target.checked)} /> I confirm the measurements and units.</label></div><button className="button primary" disabled={!token || !complete || !form.units} onClick={assess}>Run local assessment</button>{result && <div className="esi" style={{ borderLeftColor: result.prediction.esi_color }}><b>{result.prediction.esi_label}</b><p>{result.prediction.clinical_rationale}</p></div>}</section> : <section className="voice-hero">
      <div className="voice-mode-controls" aria-label="Voice controls">
        <button className={`hero-mic ${voiceActivity === "listening" ? "is-listening" : ""}`} type="button" aria-label="Record voice intake" aria-pressed={voiceActivity === "listening"} onClick={() => setVoiceActivity((current) => current === "listening" ? "idle" : "listening")}><span className="sound-rings" aria-hidden="true" /><RecordingIcon /><span className="voice-bars" aria-hidden="true"><i /><i /><i /><i /><i /></span></button>
        <button className={`hero-speaker ${voiceActivity === "speaking" ? "is-speaking" : ""}`} type="button" aria-label="Play audio guidance" aria-pressed={voiceActivity === "speaking"} onClick={() => setVoiceActivity((current) => current === "speaking" ? "idle" : "speaking")}><span className="sound-rings" aria-hidden="true" /><SpeakerIcon /></button>
      </div>
    </section>}
    {!manualOpen && queue.length > 0 && <aside className="priority-float" aria-label="Highest-priority cases"><ol className="priority-list">{queue.map((entry) => <li key={entry.assessment_id}><span className="queue-esi" style={{ backgroundColor: entry.esi_color }}>{entry.esi_label}</span><strong>{entry.ticket_number}</strong><small>{entry.next_reassessment_due_at ? new Date(entry.next_reassessment_due_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "—"}</small></li>)}</ol></aside>}
  </div>;
}

function NumberField({ label, unit, value, onChange }: { label: string; unit: string; value: string; onChange: (value: string) => void }) { return <label>{label}<span className="input-unit"><input type="number" value={value} onChange={(event) => onChange(event.target.value)} /><i>{unit}</i></span></label>; }
function RecordingIcon() { return <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="8" y="3" width="8" height="12" rx="4" fill="none" stroke="currentColor" strokeWidth="1.8" /><path d="M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v3M8.5 21h7" fill="none" stroke="currentColor" strokeLinecap="round" strokeWidth="1.8" /></svg>; }
function SpeakerIcon() { return <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 10h4l5-4v12l-5-4H4zM16 9a4 4 0 0 1 0 6M18.5 6.5a7.5 7.5 0 0 1 0 11" fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" /></svg>; }
function VoiceSettings({ onClose }: { onClose: () => void }) { return <section className="settings-workspace"><div className="compact-settings"><label>Patient language<select defaultValue="en"><option value="en">English</option><option value="es">Español</option><option value="de">Deutsch</option><option value="fr">Français</option><option value="it">Italiano</option><option value="pt">Português</option><option value="nl">Nederlands</option><option value="pl">Polski</option><option value="sv">Svenska</option><option value="da">Dansk</option><option value="fi">Suomi</option><option value="ro">Română</option><option value="el">Ελληνικά</option><option value="cs">Čeština</option></select></label><label>Clinical input<select defaultValue="voice"><option value="voice">Voice</option><option value="manual">Manual</option></select></label><label>Audio response<select defaultValue="enabled"><option value="enabled">Enabled</option><option value="muted">Muted</option></select></label></div><button className="button primary" type="button" onClick={onClose}>Save</button></section>; }
