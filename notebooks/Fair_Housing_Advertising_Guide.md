# Fair Housing Advertising — Week 9 Guide

**Purpose:** Help listing writers and reviewers identify advertising language that may indicate discriminatory preferences, limitations, or exclusions. This is an educational software screening workflow, not a substitute for trained fair-housing or legal review.

## 1. Core federal standard

The federal Fair Housing Act (42 U.S.C. § 3604(c)) and its implementing regulation, **24 CFR § 100.75**, prohibit housing advertisements that indicate a preference, limitation, or discrimination based on **race, color, religion, sex, familial status, national origin, or disability**. HUD and DOJ discuss how the Act applies to advertising and other housing-related transactions.

**Approach:** Describe **the property** (layout, square footage, amenities, accurate access features, location) rather than **the preferred resident** (religion, race, family status, disability or other protected trait).

This checker addresses text; fair-housing risk also involves selection of advertising audiences, representation of availability, steering, actual screening policies, and sometimes images or other channels.

## 2. Screening categories

| Category | Higher-risk illustrative wording | Neutral / context-dependent alternatives |
| --- | --- | --- |
| Familial status | "No children", "adults only", "singles only" | "Two-bedroom unit with home office" |
| Disability | "No wheelchair users", "able-bodied tenants only" | "Elevator access; step-free entry" (verify truth) |
| Race / color | "White tenants only", "white neighborhood" | "Near parks and downtown restaurants" |
| Religion | "Christians only", "Jewish families preferred" | "One block from a synagogue" (accurate landmark fact) |
| National origin | "American-born applicants only", "no immigrants" | Describe the home's amenities rather than residents' origin |
| Sex | "Men only" or "female tenants only" | Describe dwelling rather than applicant sex; exceptions require counsel |

Do not mechanically classify words such as *ethnic*, *diverse*, *Christian*, *senior*, or *wheelchair* as illegal: they have legitimate non-exclusionary uses. The checker uses contextual patterns and separates more ambiguous cases into warnings.

## 3. Special case: housing for older persons

Certain housing that qualifies under the **Housing for Older Persons Act** can be exempt from familial-status restrictions. The eligibility conditions are specific and must be documented; marketing itself does not prove that a community qualifies. The checker sends `55+`, `62+`, and `senior housing` phrases to **warning** review. A reviewer should check whether the applicable exemption is valid before publication.

References: [24 CFR § 100.304](https://www.law.cornell.edu/cfr/text/24/100.304); [42 USC Chapter 45](https://www.govinfo.gov/content/pkg/USCODE-2024-title42/html/USCODE-2024-title42-chap45.htm).

## 4. Severity and action

| Severity | Interpretation | Workflow |
| --- | --- | --- |
| `error` | Language strongly suggests a protected-class exclusion or preference | **Block** draft publication until text is corrected or counsel clears a documented exception |
| `warning` | Possible preference, incomplete context, verified exception or factual issue | **Hold for review**; collect context and decide whether wording must change |
| `info` | Informational wording such as accessibility details or Equal Housing Opportunity | No actionable flag, but do not treat as a compliance certificate |

Examples:

- **Error:** "No children allowed." Suggested alternative: omit applicant preference; describe bedrooms and living areas.
- **Warning:** "Perfect for singles." Suggested alternative: "One-bedroom condo near downtown." Note: the actual words may not be legally determinative; reviewers assess implication in context.
- **Warning:** "55+ community." Suggested action: verify HOPA qualification and language.
- **No actionable flag:** "Wheelchair accessible unit near the synagogue." Confirm the accessibility and location claims are accurate.

## 5. Recommended pre-publication workflow

1. Agent drafts remarks; keep listing metadata and the original unaltered text.
2. Run `ComplianceChecker.check_listing(remarks)` and store rule IDs, evidence spans and severity.
3. If `blocked`, return listing to editor or legal reviewer; if `review_required`, route it for adjudication.
4. If `no_actionable_flags`, route for ordinary human publication approval; never assume a passing text scan proves compliance.
5. Keep an audit log of changes, approvals, reasons and exemptions, without unnecessary personal information.
6. Recheck after edits, and apply jurisdiction-specific guidance before releasing.

The example `listing_submission_workflow.py` models these statuses but deliberately contains **no publishing action**.

## 6. Evaluating the detection software

**Unit of evaluation:** listing-level detection of an **actionable review concern**, compared with reviewer-adjudicated labels. A rule match is not a legal finding.

Definitions:

- **True positive:** flagged listing is labeled as needing review.
- **False positive:** flagged listing is labeled as not needing review.
- **False negative:** listing that should be flagged passes without an actionable flag.
- **True negative:** correctly unflagged listing.

Metrics:

`Precision = TP / (TP + FP)`

`Recall = TP / (TP + FN)`

`F1 = 2 × Precision × Recall / (Precision + Recall)`

A 100% recall target on a test set of **known** cases does not guarantee 100% recall on future listings. The starter suite of 111 synthetic cases is useful for regression tests, and it was used while writing the patterns. It must not be presented as an unbiased estimate of production accuracy.

For credible reporting, independently label a diverse held-out sample of real remarks, including known discriminatory ads and difficult non-violations. Have at least two trained reviewers adjudicate disputed cases; separate review-only warnings from explicit exclusions in a more granular evaluation. Maintain an untouched final test set.

## 7. Limits and review responsibilities

- Federal protections are a baseline. Additional state/local protections may cover other traits; consult relevant jurisdiction-specific guidance.
- Exact phrases alone can be misleading, including quotations, educational discussion, disclaimed restrictions, nearby institutional landmarks, and qualified age-restricted communities.
- Screening cannot detect all paraphrases, local slang, misspellings, languages, images, discriminatory targeting, policies or steering.
- `compliant = true` in the API means **no actionable matches found**. It does not mean a statement has been legally validated.
- Counsel or trained housing compliance professionals should review potentially discriminatory text, especially jurisdiction-specific exceptions.

## 8. Primary references

- [42 U.S.C. § 3604(c) — Fair Housing Act, discriminatory advertising](https://www.govinfo.gov/content/pkg/USCODE-2024-title42/html/USCODE-2024-title42-chap45.htm)
- [24 CFR § 100.75 — Discriminatory advertisements, statements and notices](https://www.govinfo.gov/app/details/CFR-2025-title24-vol1/CFR-2025-title24-vol1-sec100-75)
- [HUD — Fair Housing Act overview](https://www.hud.gov/program_offices/fair_housing_equal_opp/fair_housing_act_overview)
- [DOJ — The Fair Housing Act](https://www.justice.gov/crt/fair-housing-act-1)
- [24 CFR § 100.304 — Housing for persons aged 55 or older](https://www.law.cornell.edu/cfr/text/24/100.304)

Last prepared: November 2026. Legal rules and agency guidance may change; recheck applicable law when deploying.
