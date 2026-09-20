export function Status({children, kind="info"}:{children:React.ReactNode;kind?:"info"|"success"|"warning"|"critical"}){return <p className={`status ${kind}`}><span aria-hidden>●</span>{children}</p>}
