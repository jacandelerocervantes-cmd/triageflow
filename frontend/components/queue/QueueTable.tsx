"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { api } from "@/lib/api/client";
import { useClinicianSession } from "@/lib/auth/ClinicianSession";
import type { QueueEntry } from "@/types/api";

const DEMO_PRIORITY_QUEUE: QueueEntry[] = [
  { assessment_id: "RA-DEMO-001", encounter_id: "ENC-DEMO-001", ticket_number: "TK-3B342F", esi_level: 1, esi_label: "ESI-1 Immediate", esi_color: "#DC2626", arrival_time: "2026-09-20T10:10:00Z", last_assessed_at: "2026-09-20T10:10:00Z", next_reassessment_due_at: "2026-09-20T10:15:00Z", reassessment_count: 0, is_safety_override: true, nurse_validated: false },
  { assessment_id: "RA-DEMO-002", encounter_id: "ENC-DEMO-002", ticket_number: "TK-71197D", esi_level: 2, esi_label: "ESI-2 Emergent", esi_color: "#EA580C", arrival_time: "2026-09-20T10:11:00Z", last_assessed_at: "2026-09-20T10:11:00Z", next_reassessment_due_at: "2026-09-20T10:25:00Z", reassessment_count: 0, is_safety_override: true, nurse_validated: false },
  { assessment_id: "RA-DEMO-003", encounter_id: "ENC-DEMO-003", ticket_number: "TK-506E74", esi_level: 2, esi_label: "ESI-2 Emergent", esi_color: "#EA580C", arrival_time: "2026-09-20T10:12:00Z", last_assessed_at: "2026-09-20T10:12:00Z", next_reassessment_due_at: "2026-09-20T10:26:00Z", reassessment_count: 0, is_safety_override: true, nurse_validated: false },
];

export function QueueTable() {
  const { token } = useClinicianSession();
  const [items, setItems] = useState<QueueEntry[]>(DEMO_PRIORITY_QUEUE);
  async function load() {
    if (!token) return;
    const result = await api.queue(token);
    if ("data" in result) setItems(result.data.queue);
  }
  useEffect(() => { void load(); }, [token]);
  return <div className="table-wrap"><table><thead><tr><th>Assessment ID</th><th>Arrival</th><th>Validation</th><th>ESI</th><th>Reassessment due</th><th>Safety</th><th>Action</th></tr></thead><tbody>{items.map((entry) => <tr key={entry.assessment_id}><td>{entry.assessment_id}</td><td>{new Date(entry.arrival_time).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</td><td>{entry.nurse_validated ? "Validated" : "Awaiting validation"}</td><td><span className="esi-mark" style={{ background: entry.esi_color }} />{entry.esi_label}</td><td>{new Date(entry.next_reassessment_due_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</td><td>{entry.is_safety_override ? "Safety override" : "—"}</td><td><Link className="text-link" href={`/cases/${entry.assessment_id}`}>Open case</Link></td></tr>)}</tbody></table></div>;
}
