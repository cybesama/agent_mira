"""
AgentMira Buyer Lead Intake Agent — LangGraph version
------------------------------------------------------
Processes incoming buyer inquiries against the Miami MLS dataset and
produces a Lead Brief (Markdown) for the realtor.

Graph shape:
    extract → search ──(< 3 results, attempt < 2)──► search  (retry with broadened criteria)
                     ──(≥ 3 results OR attempt ≥ 2)──► rank → compile → END

Usage:
    python agent.py --input data/sample_buyer_inquiries.json
    python agent.py --lead '{"lead_id": "LEAD-2026-013", "buyer_name": "Jane", "message": "..."}'
    python agent.py --input data/sample_buyer_inquiries.json --output my_briefs/
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

load_dotenv()

from tools import (
    compile_lead_brief,
    extract_buyer_requirements,
    rank_and_explain_matches,
    search_mls_listings,
)
    

# ── State ──────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    lead: dict                      # original lead dict (input)
    profile: dict | None            # output of extract_buyer_requirements
    listings: dict | None           # output of search_mls_listings
    ranked_matches_json: str | None # output of rank_and_explain_matches
    brief_markdown: str | None      # output of compile_lead_brief
    search_notes: str               # human-readable note if search was broadened
    search_attempts: int            # how many times search has run (cap at 2)


# ── Nodes ──────────────────────────────────────────────────────────────────────

def node_extract(state: AgentState) -> dict:
    """Parse the buyer's free-text message into a structured BuyerProfile."""
    message = state["lead"].get("message", "")
    print("  → Extracting buyer requirements...", end="", flush=True)
    profile = extract_buyer_requirements(message)
    print(" done")
    return {"profile": profile}


def node_search(state: AgentState) -> dict:
    """Search MLS listings. On the second attempt, criteria are broadened automatically."""
    profile = state["profile"]
    attempts = state.get("search_attempts", 0)
    notes = state.get("search_notes", "")

    neighborhoods = profile.get("neighborhoods", [])
    budget_max = profile.get("budget_max")
    bedrooms_min = profile.get("bedrooms_min")
    bedrooms_max = profile.get("bedrooms_max")
    property_types = profile.get("property_types") or None
    required_features = profile.get("required_features") or None

    # First retry: drop neighborhood filter to search all of Miami
    if attempts == 1 and neighborhoods:
        notes = "Search broadened to all neighborhoods after initial query returned fewer than 3 results."
        neighborhoods = []
    # Second retry: also raise budget ceiling by 20%
    elif attempts == 1 and budget_max:
        budget_max = int(budget_max * 1.2)
        notes = f"Budget ceiling raised 20% to ${budget_max:,} after broadened neighborhood search still returned fewer than 3 results."

    print("  → Searching MLS...", end="", flush=True)
    listings = search_mls_listings(
        neighborhoods=neighborhoods,
        budget_max=budget_max,
        bedrooms_min=bedrooms_min,
        bedrooms_max=bedrooms_max,
        property_types=property_types,
        required_features=required_features,
    )
    print(" done")
    print(f"     {listings['total_found']} candidates · returning top {listings['returned']}")

    return {
        "listings": listings,
        "search_attempts": attempts + 1,
        "search_notes": notes,
    }


def node_rank(state: AgentState) -> dict:
    """Score and rank the top candidate listings against buyer requirements."""
    print("  → Ranking matches...", end="", flush=True)
    ranked = rank_and_explain_matches(
        profile_json=json.dumps(state["profile"]),
        listings_json=json.dumps(state["listings"]["listings"]),
    )
    print(" done")
    return {"ranked_matches_json": ranked}


def node_compile(state: AgentState) -> dict:
    """Assemble the final Lead Brief Markdown document."""
    lead = state["lead"]
    print("  → Compiling brief...", end="", flush=True)
    brief = compile_lead_brief(
        buyer_name=lead.get("buyer_name", "Unknown Buyer"),
        lead_id=lead.get("lead_id", "UNKNOWN"),
        channel=lead.get("channel", "unknown"),
        received_at=lead.get("received_at", ""),
        profile_json=json.dumps(state["profile"]),
        ranked_matches_json=state["ranked_matches_json"] or "[]",
        search_notes=state.get("search_notes", ""),
    )
    print(" done")
    return {"brief_markdown": brief}


# ── Conditional edge ───────────────────────────────────────────────────────────

def route_after_search(state: AgentState) -> str:
    """
    After a search completes, decide the next node:
      - "search"  → fewer than 3 results AND we haven't retried yet
      - "rank"    → enough results, or we've already broadened once
    """
    returned = state.get("listings", {}).get("returned", 0)
    attempts = state.get("search_attempts", 0)
    if returned < 3 and attempts < 2:
        return "search"
    return "rank"


# ── Graph ──────────────────────────────────────────────────────────────────────

def _build_graph():
    g = StateGraph(AgentState)

    g.add_node("extract", node_extract)
    g.add_node("search",  node_search)
    g.add_node("rank",    node_rank)
    g.add_node("compile", node_compile)

    g.set_entry_point("extract")
    g.add_edge("extract", "search")
    g.add_conditional_edges("search", route_after_search, {"search": "search", "rank": "rank"})
    g.add_edge("rank", "compile")
    g.add_edge("compile", END)

    return g.compile()


_graph = _build_graph()


# ── Public API ─────────────────────────────────────────────────────────────────

def process_lead(lead: dict, output_dir: Path) -> str | None:
    lead_id = lead.get("lead_id", "UNKNOWN")
    buyer_name = lead.get("buyer_name", "Unknown Buyer")

    print(f"\n{'─' * 60}")
    print(f"  {lead_id}  ·  {buyer_name}")
    print(f"{'─' * 60}")

    initial_state: AgentState = {
        "lead": lead,
        "profile": None,
        "listings": None,
        "ranked_matches_json": None,
        "brief_markdown": None,
        "search_notes": "",
        "search_attempts": 0,
    }

    final_state = _graph.invoke(initial_state)
    brief_markdown = final_state.get("brief_markdown")

    if brief_markdown:
        output_path = output_dir / f"{lead_id}.md"
        output_path.write_text(brief_markdown, encoding="utf-8")
        print(f"  ✓ Brief saved → {output_path}")
    else:
        print(f"  ✗ No brief generated for {lead_id}")

    return brief_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="AgentMira Buyer Lead Intake Agent")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", metavar="FILE", help="JSON file containing one or more buyer leads")
    group.add_argument("--lead", metavar="JSON", help="Single lead as a JSON string")
    parser.add_argument("--output", metavar="DIR", default="output", help="Output directory (default: output/)")
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not set. Copy .env.example to .env and add your key.")
        sys.exit(1)

    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    if args.input:
        with open(args.input, encoding="utf-8") as f:
            leads = json.load(f)
        if isinstance(leads, dict):
            leads = [leads]
    elif args.lead == "-":
        leads = [json.loads(sys.stdin.read())]
    else:
        leads = [json.loads(args.lead)]

    print(f"\nAgentMira Lead Intake Agent — processing {len(leads)} lead(s)\n")

    success, failed = 0, 0
    for lead in leads:
        try:
            process_lead(lead, output_dir)
            success += 1
        except Exception as e:
            print(f"  ✗ Error on {lead.get('lead_id', '?')}: {e}")
            failed += 1

    print(f"\n{'─' * 60}")
    print(f"  Done. {success} brief(s) saved to {output_dir}/")
    if failed:
        print(f"  {failed} lead(s) failed — check errors above.")
    print(f"{'─' * 60}\n")


if __name__ == "__main__":
    main()
