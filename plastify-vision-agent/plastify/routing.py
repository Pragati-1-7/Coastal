"""Turn one fused assessment into work orders for the responsible parties.

Every frame the VLM returns structured facts (status, water condition, hazards, flow blocked,
waste on the banks...). Each rule below maps a fact to the department that can act on it, so the
boom crew only sees cleaning jobs, the pollution board only sees water-quality jobs, and so on.
Rules are deterministic and explainable: each task carries the evidence that triggered it.
"""
from __future__ import annotations

SEVERITY = {"UNCLEAR": -1, "EMPTY": 0, "LOW": 1, "MODERATE": 2, "HIGH": 3, "OVERFLOWING": 4}

# Tasks of these kinds are closed automatically when the camera later sees the boom clear.
AUTO_CLOSE_ON_CLEAR = {"clear_boom", "unblock_flow", "collection_drive"}

# A 4B VLM over-reports hazards from a fixed list (in tests it named syringes or a dead animal on clean
# canals). These findings therefore go to the control room first ("verify:<kind>"); a person confirms
# with one click and the task is forwarded to the right party. Set routing.verify_hazards: false to skip.
VERIFY_FIRST = {"biomedical", "sanitation", "fire"}
PARTY_NAMES = {"health": "Public Health", "ward_office": "the ward office"}

PLASTIC_WORDS = ("plastic", "bottle", "bag", "wrapper", "packet", "sachet", "thermocol", "styrofoam", "pet", "polythene")

KINDS = {
    "review": ("control_room", "Verify camera assessment"),
    "clear_boom": ("swm", "Clear floating waste at the boom"),
    "unblock_flow": ("storm_water_drains", "Water flow blocked: clear the channel"),
    "pollution_check": ("pollution_board", "Possible chemical / oil pollution in the water"),
    "biomedical": ("health", "Medical / sharp waste in the nallah"),
    "sanitation": ("health", "Sanitation hazard (dead animal / sewage overflow)"),
    "fire": ("ward_office", "Fire or smoke near the nallah"),
    "dumping_hotspot": ("ward_office", "Garbage dumped on the nallah bank"),
    "collection_drive": ("recycling_partners", "Plastic-heavy waste: run a collection drive upstream"),
}


def _plastic_heavy(yolo: dict, vlm: dict) -> bool:
    by = (yolo or {}).get("by_class") or {}
    total = sum(by.values())
    if total >= 3 and by.get("Plastic", 0) / total >= 0.4:
        return True
    words = " ".join(vlm.get("dominant_waste") or []).lower()
    return any(w in words for w in PLASTIC_WORDS)


def plan_tasks(st: dict, verify_hazards: bool = True) -> list[dict]:
    """Returns [{kind, party, priority, title, instructions, evidence}] for one agent run."""
    cam = st["camera"]
    status, sev = st["status"], st["severity"]
    v = st.get("vlm") or {}
    y = st.get("yolo") or {}
    hazards = set(v.get("hazards") or [])
    cond = v.get("water_condition", "")
    where = f"{cam['name']} (ward {cam.get('ward')}, GPS {cam.get('lat')}, {cam.get('lon')})"
    out: list[dict] = []

    def add(kind, priority, instructions, evidence):
        party, title = KINDS[kind]
        task = {"kind": kind, "party": party, "priority": priority, "title": f"{title} - {cam['name']}",
                "instructions": instructions, "evidence": evidence}
        if verify_hazards and kind in VERIFY_FIRST:
            out.append({"kind": f"verify:{kind}", "party": "control_room", "priority": priority,
                        "title": f"AI suspects: {title.lower()} - {cam['name']}",
                        "instructions": f"Check the snapshot. If you can see it, click 'Confirm & send' to forward this job "
                                        f"to {PARTY_NAMES.get(party, party)}; otherwise mark it a false alarm.\n\n"
                                        f"Job that will be sent: {instructions}",
                        "evidence": evidence, "payload": task})
        else:
            out.append(task)

    if st.get("needs_review"):
        add("review", "P2",
            f"The automatic assessment at {where} is uncertain. Open the snapshot, confirm the real "
            "status, and mark this task done (or dismissed if it was a false alarm).",
            "; ".join(st.get("reasons") or []))
    if status == "UNCLEAR":
        return out  # no field work on an unreadable / wrong-scene frame

    if sev >= SEVERITY["HIGH"]:
        add("clear_boom", "P1" if status == "OVERFLOWING" else "P2",
            f"Send the boom cleaning crew to {where}. Status {status}, about {v.get('fill_percent', '?')}% of the "
            "water surface covered. Clear the boom with nets/scoop, bag the waste, and send sorted plastic to "
            "the PlasticPay collection point. The camera will confirm and close this task when clear.",
            f"status {status}; YOLO {y.get('count', 0)} items {y.get('by_class', {})}")
    if v.get("water_flow_blocked") or status == "OVERFLOWING":
        add("unblock_flow", "P1",
            f"Water flow is blocked at {where}. Risk of local flooding and of the boom being over-topped. "
            "Deploy desilting / suction equipment, check culverts and screens downstream.",
            f"flow blocked={v.get('water_flow_blocked')}; status {status}")
    if cond in ("oily_sheen", "foamy", "discoloured") or hazards & {"oil_or_chemical", "foam"}:
        add("pollution_check", "P2",
            f"Water at {where} looks {cond.replace('_', ' ') or 'polluted'}"
            f"{' with ' + ', '.join(sorted(hazards & {'oil_or_chemical', 'foam'})).replace('_', ' ') if hazards & {'oil_or_chemical', 'foam'} else ''}. "
            "Collect a water sample, trace upstream outfalls for illegal industrial discharge.",
            f"water_condition={cond}; hazards={sorted(hazards)}")
    if "sharp_or_medical" in hazards:
        add("biomedical", "P1",
            f"Medical or sharp waste seen at {where}. Crew must not handle it bare-handed: send the authorised "
            "biomedical waste handler, and warn waste pickers in nearby lanes.",
            f"hazards={sorted(hazards)}")
    if hazards & {"dead_animal", "sewage"}:
        add("sanitation", "P2",
            f"{', '.join(sorted(hazards & {'dead_animal', 'sewage'})).replace('_', ' ')} at {where}. "
            "Arrange carcass removal / sewage line inspection and disinfection; check for mosquito breeding.",
            f"hazards={sorted(hazards)}")
    if "fire_or_smoke" in hazards:
        add("fire", "P1",
            f"Fire or smoke seen at {where} (often garbage burning). Alert the fire brigade (101) if active, "
            "and stop open burning of waste.", f"hazards={sorted(hazards)}")
    if v.get("dumping_on_bank"):
        add("dumping_hotspot", "P3",
            f"Garbage is being dumped on the bank at {where}. Schedule bank sweeping, place a community bin, "
            "and add this spot to the clean-up marshal patrol.", "dumping_on_bank=true")
    if sev >= SEVERITY["MODERATE"] and _plastic_heavy(y, v):
        add("collection_drive", "P3",
            f"Much of the waste at {where} is plastic. Run a PlasticPay door-to-door collection drive in the "
            "lanes upstream of this boom this week, so the plastic is sold instead of dumped.",
            f"YOLO classes {y.get('by_class', {})}; VLM dominant waste {v.get('dominant_waste')}")
    return out
