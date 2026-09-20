"use client";
import Link from "next/link";
import { useEffect,useState } from "react";
import { useParams } from "next/navigation";
import { AppShell } from "@/components/app-shell/AppShell";
import { api } from "@/lib/api/client";
import { useClinicianSession } from "@/lib/auth/ClinicianSession";
import type { RiskAssessment } from "@/types/api";
export default function CasePage(){const{assessmentId}=useParams<{assessmentId:string}>();const{token}=useClinicianSession();const[data,setData]=useState<RiskAssessment>();const[error,setError]=useState("");useEffect(()=>{if(!token){setError("Clinician authentication is required to access this action.");return;}void api.assessment(assessmentId,token).then(result=>{"data"in result?setData(result.data):setError(result.error);});},[assessmentId,token]);const prediction=data?.prediction;return <AppShell crumb="Case detail"><Link href="/queue">Back to queue</Link><h1>{assessmentId}</h1>{error?<p>{error}</p>:!data?<p>Loading case</p>:<section><p>{data.occurrence_datetime}</p><h2>Local clinical rationale</h2><p>{prediction?.clinical_rationale}</p><h2>Local factors</h2>{prediction?.attributions.map(item=><p key={item.feature_name}>{item.display_name}: {String(item.value)} ({item.direction})</p>)}{prediction?.supplementary_explanation&&<section><h2>Supplementary explanation</h2><p>{prediction.supplementary_explanation.source==="featherless"?"Featherless":"Local fallback"}</p><p>{prediction.supplementary_explanation.text}</p><p>Fallback used: {prediction.supplementary_explanation.used_local_fallback?"Yes":"No"}</p></section>}</section>}</AppShell>}
