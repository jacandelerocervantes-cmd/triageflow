import { NextResponse } from "next/server";
import type { NextRequest } from "next/server";
export function proxy(_request:NextRequest){const response=NextResponse.next();response.headers.set("X-Content-Type-Options","nosniff");response.headers.set("Referrer-Policy","no-referrer");response.headers.set("X-Frame-Options","DENY");return response;}
export const config={matcher:["/((?!_next|.*\\.(?:svg|png|jpg|jpeg|gif|webp|ico)$).*)"]};
