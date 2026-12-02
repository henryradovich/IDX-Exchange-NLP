#!/usr/bin/env python3
"""Explainable, rule-based screening of housing listing advertising text.

Screening is NOT a determination of legal compliance. Humans must review flags,
and no-flags results must not be represented as legal clearance.
Standard library only; imports work from a standalone scripts/ directory.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

SEVERITY_ORDER = {"error": 3, "warning": 2, "info": 1}

@dataclass(frozen=True)
class Rule:
    id: str
    category: str
    severity: str
    regex: str
    message: str
    recommendation: str


# Explicit exclusionary preferences are high-priority; terms that may reflect
# demographics or qualified senior housing are routed to human review.
# This is a representative starter library, not an exhaustive legal dictionary.
RULES: tuple[Rule, ...] = (
    # Familial status
    Rule("fam_no_children", "familial_status", "error", r"\b(?:no|without)\s+(?:young\s+)?(?:children|kids|families\s+with\s+children)\b", "Text appears to exclude households with children.", "Describe property features instead of who may live there."),
    Rule("fam_child_free", "familial_status", "error", r"\b(?:child[\s-]?free|kid[\s-]?free)\s+(?:housing|apartments?|community|building|rentals?)\b", "Text may indicate a children-exclusion policy.", "Remove resident restrictions unless a documented legal exception has been reviewed."),
    Rule("fam_children_prohibited", "familial_status", "error", r"\b(?:children|kids|families\s+with\s+children)\s+(?:are\s+)?(?:not\s+allowed|prohibited|not\s+permitted|need\s+not\s+apply)\b", "Text explicitly excludes households with children.", "Remove the exclusion and have housing counsel review any proposed restriction."),
    Rule("fam_adults_only", "familial_status", "error", r"\b(?:adults?\s+only|only\s+adults?\s+(?:may\s+)?(?:apply|live|rent)|no\s+families)\b", "Text indicates an adults-only preference; specific older-person housing exceptions may apply.", "Remove or hold for documented qualified-housing review."),
    Rule("fam_singles_only", "familial_status", "error", r"\b(?:singles\s+only|only\s+(?:for\s+)?singles|couples\s+only)\b", "Text appears to limit who may reside here based on household composition.", "Describe the dwelling, not preferred occupants."),
    Rule("fam_pregnancy", "familial_status", "error", r"\b(?:no\s+pregnant\s+(?:women|people|tenants)|pregnant\s+(?:women|people|tenants)\s+not\s+allowed)\b", "Text appears to exclude pregnant applicants.", "Remove applicant exclusions."),
    Rule("fam_preference", "familial_status", "warning", r"\b(?:perfect|ideal|great|suitable)\s+for\s+(?:single(?:s|\s+professionals?)|childless\s+couples|adults\s+without\s+children)\b", "Occupant-oriented marketing may communicate a preference about household composition.", "Use neutral descriptions of rooms, amenities, and location."),
    Rule("fam_senior", "familial_status", "warning", r"(?:\b(?:55|62)\s*\+(?!\w)|\b(?:age\s*55|age\s*62)\s*(?:and\s+)?(?:over|older)\b|\bsenior(?:s)?[\s-]+only\b|\bsenior\s+(?:housing|community|living)\b)", "Age-restricted or senior-housing language requires verification of any applicable exception.", "Verify applicable housing-for-older-persons requirements and documentation before publication."),

    # Disability
    Rule("dis_wheelchair", "disability", "error", r"\b(?:no\s+wheelchair(?:s|\s+users)?|wheelchair\s+users?\s+(?:not\s+allowed|prohibited|need\s+not\s+apply))\b", "Text appears to exclude wheelchair users.", "Remove disability-based eligibility language."),
    Rule("dis_able_bodied", "disability", "error", r"\b(?:able[\s-]?bodied\s+(?:only|(?:tenants|residents|applicants)\s+only)|must\s+be\s+able[\s-]?bodied|physically\s+fit\s+(?:tenants|residents|applicants)\s+(?:only|(?:can|may|must)\s+(?:live|apply|rent))|only\s+physically\s+fit\s+(?:tenants|residents|applicants)\s+(?:can|may|must)\s+(?:live|apply|rent))\b", "Text appears to require applicants to be able-bodied.", "Describe objective building features rather than applicant physical abilities."),
    Rule("dis_exclusion", "disability", "error", r"\b(?:no\s+disabled\s+(?:people|persons|tenants|residents)|disabled\s+(?:people|persons|tenants|residents)\s+(?:not\s+allowed|need\s+not\s+apply))\b", "Text appears to exclude people with disabilities.", "Remove disability-based exclusions."),
    Rule("dis_service_animals", "disability", "error", r"\b(?:no\s+service\s+animals|service\s+animals\s+(?:not\s+allowed|prohibited)|no\s+assistance\s+animals)\b", "A blanket restriction on assistance or service animals can raise fair-housing concerns.", "Refer accommodation requests to a qualified reviewer; do not equate assistance animals with pets."),
    Rule("dis_accessibility_review", "disability", "warning", r"\b(?:not\s+wheelchair[\s-]+accessible|not\s+accessible\s+to\s+(?:disabled|wheelchair)\s+(?:persons|people|users))\b", "Accessibility wording could be a factual description or an exclusion; context must be checked.", "Verify the specific accessibility features and avoid restricting who can apply."),

    # Race / color
    Rule("race_only", "race", "error", r"\b(?:whites?\s+only|blacks?\s+only|asians?\s+only|only\s+(?:white|black|asian)\s+(?:tenants|buyers|residents|families))\b", "Text explicitly indicates a race-based housing preference.", "Remove any protected-class preference."),
    Rule("race_resident_preference", "race", "error", r"\b(?:prefer(?:red)?\s+(?:white|black|asian)\s+(?:tenants|buyers|residents)|(?:white|black|asian)\s+(?:tenants|residents|buyers)\s+(?:only|preferred))\b", "Text suggests an applicant preference based on race.", "Use nondiscriminatory property descriptions."),
    Rule("race_demographics", "race", "warning", r"\b(?:predominantly|mostly|exclusively)\s+(?:white|black|asian)\s+(?:neighbou?rhood|community|area|residents)\b|\b(?:white|black|asian)\s+neighbou?rhood\b", "Neighborhood descriptions based on residents' race can imply housing preferences.", "Describe objective amenities and location rather than demographics."),
    Rule("race_ethnic_preference", "race", "warning", r"\b(?:ethnic\s+(?:neighbou?rhood|community|enclave)|diverse\s+(?:ethnic\s+)?(?:community|neighbou?rhood))\b", "Demographic marketing language may be interpreted as a resident preference.", "Consider using objective geographic and amenity descriptions instead."),
    Rule("color_preference", "color", "error", r"\b(?:light[\s-]?skinned\s+(?:tenants|buyers|residents)\s+(?:only|preferred)|dark[\s-]?skinned\s+(?:tenants|buyers|residents)\s+(?:only|preferred))\b", "Text expresses a preference related to skin color.", "Remove protected-class references."),

    # Religion
    Rule("rel_only", "religion", "error", r"\b(?:(?:christians?|jews?|muslims?|hindus?|catholics?)\s+only|only\s+(?:christian|jewish|muslim|hindu|catholic)\s+(?:tenants|residents|buyers|families))\b", "Text explicitly indicates a religious housing preference.", "Remove faith-based resident eligibility language."),
    Rule("rel_exclusion", "religion", "error", r"\b(?:no\s+(?:muslims?|christians?|jews?|hindus?|catholics?)|(?:muslims?|christians?|jews?|hindus?|catholics?)\s+(?:not\s+allowed|need\s+not\s+apply))\b", "Text appears to exclude residents because of religion.", "Remove the exclusion."),
    Rule("rel_preference", "religion", "warning", r"\b(?:christian|jewish|muslim|hindu|catholic)\s+(?:community(?!\s+cent(?:er|re)\b)|neighbou?rhood|residents\s+preferred|families\s+preferred)\b", "Religious characterization of intended residents may signal a preference.", "Use neutral facts such as proximity to named amenities rather than preferred occupants."),

    # National origin
    Rule("nat_citizens", "national_origin", "error", r"\b(?:u\.?s\.?\s+citizens?\s+only|american[\s-]?born\s+(?:only|tenants|buyers|residents)|native[\s-]?born\s+(?:only|tenants|residents))\b", "Applicant restriction references citizenship or place of birth and may raise national-origin concerns.", "Have counsel review any eligibility requirement and remove unsupported preferences."),
    Rule("nat_immigrants", "national_origin", "error", r"\b(?:no\s+immigrants?|immigrants?\s+(?:not\s+allowed|need\s+not\s+apply))\b", "Text appears to exclude people based on immigration-related identity.", "Remove the exclusion and review applicable law."),
    Rule("nat_language", "national_origin", "warning", r"\b(?:english[\s-]?speakers?\s+only|must\s+(?:speak|be\s+fluent\s+in)\s+english\s+to\s+(?:live|rent|apply))\b", "A language-based applicant restriction may implicate national-origin discrimination.", "Review the business necessity and use neutral communication arrangements if appropriate."),

    # Sex
    Rule("sex_only", "sex", "error", r"\b(?:(?:men|women|males|females)\s+only|only\s+(?:men|women|males|females)\s+(?:may\s+)?(?:apply|rent|live))\b", "Text indicates a resident preference based on sex; limited exceptions may apply in some housing arrangements.", "Remove or route to a qualified reviewer before publication."),
    Rule("sex_preference", "sex", "warning", r"\b(?:female|male|women|men)\s+(?:roommates?|tenants?|residents?)\s+(?:preferred|only)\b", "Text indicates a possible sex-based resident preference.", "Verify the type of housing and remove unsupported restrictions."),

    # Non-violating informational cues: never treated as a compliance failure
    Rule("info_equal_opportunity", "general", "info", r"\bequal\s+housing\s+opportunity\b", "Equal Housing Opportunity language detected.", "This phrase does not itself establish legal compliance."),
    Rule("info_accessible_feature", "disability", "info", r"\b(?:wheelchair\s+accessible|step[\s-]?free\s+entrance)\b", "Accessibility feature stated.", "Verify the advertised feature is accurate."),
)


class ComplianceChecker:
    """Screen text for potentially discriminatory housing-advertising language.

    ``compliant`` is a legacy convenience flag meaning only "no actionable rule
    matched"; it is NOT a legal compliance determination. `status` is preferred.
    """

    def __init__(self, rules: tuple[Rule, ...] | None = None):
        self.rules = RULES if rules is None else tuple(rules)
        for rule in self.rules:
            if rule.severity not in SEVERITY_ORDER:
                raise ValueError(f"Invalid severity {rule.severity!r} for {rule.id}")
        self._compiled = [(rule, re.compile(rule.regex, re.IGNORECASE)) for rule in self.rules]

        # Retained compatibility with the illustrative Week 9 interface.
        self.prohibited_patterns = {}
        for rule in self.rules:
            if rule.severity != "info":
                self.prohibited_patterns.setdefault(rule.category, []).append(rule.regex)

    def check_listing(self, text: str | None) -> dict[str, Any]:
        if text is None:
            text = ""
        if not isinstance(text, str):
            text = str(text)
        if not text.strip():
            return {
                "status": "review_required",
                "compliant": False,
                "can_publish_automatically": False,
                "violations": [{
                    "category": "data_quality", "pattern": "empty_remarks", "rule_id": "empty_remarks",
                    "severity": "warning", "matched_text": "", "start": 0, "end": 0,
                    "message": "No listing description supplied; screening cannot be completed.",
                    "recommendation": "Provide listing remarks for review."
                }],
                "counts": {"error": 0, "warning": 1, "info": 0},
                "disclaimer": "Automated screening only. No-flags does not establish legal compliance; human review is required.",
            }
        candidates: list[dict[str, Any]] = []
        for rule, compiled in self._compiled:
            for match in compiled.finditer(text):
                candidates.append({
                    "category": rule.category,
                    "pattern": rule.id,
                    "rule_id": rule.id,
                    "severity": rule.severity,
                    "matched_text": match.group(0),
                    "start": match.start(),
                    "end": match.end(),
                    "message": rule.message,
                    "recommendation": rule.recommendation,
                })
        # Prefer longer, higher-priority patterns if spans overlap; keep distinct
        # non-overlapping occurrences of the same term.
        candidates.sort(key=lambda item: (-SEVERITY_ORDER[item["severity"]], -(item["end"]-item["start"]), item["start"], item["rule_id"]))
        selected = []
        for candidate in candidates:
            if any(candidate["start"] < old["end"] and old["start"] < candidate["end"] for old in selected):
                continue
            selected.append(candidate)
        selected.sort(key=lambda item: (item["start"], item["end"]))
        errors = sum(x["severity"] == "error" for x in selected)
        warnings = sum(x["severity"] == "warning" for x in selected)
        status = "blocked" if errors else ("review_required" if warnings else "no_actionable_flags")
        return {
            "status": status,
            "compliant": status == "no_actionable_flags",  # automated screening only
            "can_publish_automatically": False,
            "violations": selected,  # compatibility: includes potential issues and info
            "counts": {"error": errors, "warning": warnings, "info": sum(x["severity"] == "info" for x in selected)},
            "disclaimer": "Automated screening only. No-flags does not establish legal compliance; human review is required.",
        }


if __name__ == "__main__":
    import argparse
    import json
    p = argparse.ArgumentParser(description="Screen housing-advertising text for potential fair-housing issues")
    p.add_argument("text", help="Listing description or remarks")
    args = p.parse_args()
    print(json.dumps(ComplianceChecker().check_listing(args.text), indent=2))
