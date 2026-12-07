"""Output adapters. Linear/Notion payloads are built but only sent when --send is set
and a token is present in the environment. Default is dry-run."""
import json, os
def digest(results):
    lines = ["# Weekly voice-feedback digest (synthetic data)", ""]
    by = {}
    for r in results:
        s = r["signal"]
        if "theme" in s: by.setdefault(s["theme"], []).append(r)
    for th, rs in sorted(by.items(), key=lambda kv: -sum(r["signal"]["severity"] for r in kv[1])):
        lines.append(f"## {th} ({len(rs)} clips, max severity {max(r['signal']['severity'] for r in rs)})")
        for r in rs:
            s = r["signal"]; flag = " [needs review]" if s.get("needs_review") else ""
            lines.append(f"- {r['clip']}: {s['sentiment']}, sev {s['severity']}{' , feature request' if s['feature_request'] else ''}. \"{s['quote']}\"{flag}")
        lines.append("")
    return "\n".join(lines)
def linear_payload(r, team_id="TEAM_ID"):
    s = r["signal"]
    return {"query": "mutation($i:IssueCreateInput!){issueCreate(input:$i){success}}",
            "variables": {"i": {"teamId": team_id, "title": f"[{s['theme']}] {s['summary'][:80]}",
                                "description": f"Quote: \"{s['quote']}\"\nSentiment: {s['sentiment']}\nSeverity: {s['severity']}",
                                "priority": {5: 1, 4: 2, 3: 3, 2: 4, 1: 4}[s["severity"]]}}}
def run(results, send=False):
    items = [linear_payload(r) for r in results if "theme" in r["signal"] and r["signal"]["severity"] >= 3]
    if send and os.environ.get("LINEAR_API_KEY"): raise NotImplementedError("live send intentionally left to the user")
    return items
