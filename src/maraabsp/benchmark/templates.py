"""Families and surface phrasings.
  dev   train/dev/calibration families; the lexical cues were written from this set
  test  test families; SEEN (its extractor results were inspected). Frozen, never edited or tuned on
  dev2  develops the semantic extractor (train and dev families only)
  test2 FRESH test set for the test families, written after the extractors were frozen (b98d70e).
        Never tune anything on it. It has as many phrasings per slot as 'test'"""

def fam(item, qty, unit, limits, statuses, groups, roles, prereqs, docs, event):
    return dict(item=item, qty=qty, unit=unit, limits=limits, statuses=statuses, groups=groups,
                roles=roles, prereqs=prereqs, docs=docs, event=event)

FAMILIES = {
 "expense": fam("expense claim", "claim amount", "USD", [200, 350, 500, 800],
    ["client emergency", "field deployment"], ["contractor", "intern"], ["department head", "finance officer"],
    ["an itemised receipt", "a project code"], [("a cost form", "a travel log")], "the date of purchase"),
 "leave": fam("leave request", "leave length", "days", [5, 10, 15, 20],
    ["medical hardship", "family bereavement"], ["probationary employee", "casual worker"], ["line manager", "HR director"],
    ["a handover plan", "a signed leave form"], [("a cover schedule", "a contact sheet")], "the leave notice"),
 "it_permissions": fam("software permission request", "access duration", "hours", [8, 24, 48, 72],
    ["incident response", "system migration"], ["guest user", "temporary worker"], ["security lead", "system owner"],
    ["security training", "a device check"], [("a risk form", "a rollback plan")], "the access ticket"),
 "travel": fam("business trip request", "trip budget", "EUR", [600, 900, 1500, 2500],
    ["executive delegation", "disaster relief"], ["visiting scholar", "volunteer"], ["travel manager", "regional director"],
    ["a trip itinerary", "travel insurance"], [("a visa copy", "a health form")], "the trip announcement"),
 "vendor_payment": fam("vendor payment", "invoice amount", "GBP", [1000, 2500, 4000, 7500],
    ["utility continuity", "legal settlement"], ["unregistered vendor", "overseas reseller"], ["accounts manager", "treasurer"],
    ["a matched purchase order", "a tax certificate"], [("a delivery note", "a bank letter")], "the invoice date"),
 "data_access": fam("data access request", "number of records", "records", [100, 500, 1000, 5000],
    ["public health investigation", "court order"], ["external analyst", "student researcher"], ["data steward", "privacy officer"],
    ["privacy training", "an ethics approval number"], [("a storage plan", "a confidentiality form")], "the ethics decision"),
 "procurement": fam("purchase order", "order value", "AUD", [2000, 5000, 8000, 12000],
    ["safety repair", "sole supplier"], ["trial supplier", "suspended buyer"], ["procurement lead", "budget holder"],
    ["a written quotation", "a budget code"], [("a supplier form", "a warranty sheet")], "the quotation date"),
 "facility_access": fam("facility access request", "group size", "people", [4, 8, 12, 20],
    ["emergency maintenance", "fire inspection"], ["unescorted visitor", "delivery driver"], ["site supervisor", "safety manager"],
    ["a safety briefing", "a visitor badge"], [("an identity form", "an equipment list")], "the safety briefing"),
}
SPLITS = {"train": ["expense", "leave", "it_permissions"], "dev": ["travel"],
          "calibration": ["vendor_payment"], "test": ["data_access", "procurement", "facility_access"]}

TARGET = {  # how an exception names the check it waives
 "dev": {"threshold": "the limit on the {qty}", "prerequisite": "the requirement for {prereq}",
         "temporal": "the submission deadline"},
 "test": {"threshold": "the cap on the {qty}", "prerequisite": "the need for {prereq}",
          "temporal": "the filing window"},
 "dev2": {"threshold": "the ceiling for the {qty}", "prerequisite": "the rule about {prereq}",
          "temporal": "the time allowance"},
 "test2": {"threshold": "the top figure for the {qty}", "prerequisite": "the {prereq} step",
           "temporal": "the cut-off day"}}

PHRASES = {
 "dev": {
  "rule": ["A {item} is permitted when every condition in this policy is satisfied.",
           "Staff may submit a {item}, and it is allowed if all conditions below are met."],
  "threshold": ["The {qty} must not exceed the limit of {limit} {unit}.",
                "The maximum {qty} is {limit} {unit}."],
  "boundary": ["A {qty} exactly equal to the limit is {incl_dev} the limit.",],
  "exception": ["However, {target} does not apply if the case is designated as {status}.",
                "Except that cases designated as {status} are exempt from {target}."],
  "prerequisite": ["The requester must first provide {prereq}.",
                   "Before submission, {prereq} is required."],
  "authorization": ["The {item} must be approved by the {role}.",
                    "Written approval from the {role} is required."],
  "temporal": ["The {item} must be submitted within {days} days of {event}.",
               "The submission deadline is {days} days after {event}."],
  "negation": ["A {item} from a requester who is classed as {group} is not permitted.",
               "Requesters classed as {group} cannot make a {item}."],
  "conjunctive": ["Both {doc1} and {doc2} must be attached.",
                  "The file must contain {doc1} as well as {doc2}."]},
 "test": {
  "rule": ["This document governs each {item}, which is granted once all of its provisions hold.",
           "Anyone may lodge a {item}; it goes ahead provided that each provision here holds."],
  "threshold": ["The {qty} is capped at {limit} {unit}.",
                "Nothing above {limit} {unit} is accepted as the {qty}."],
  "boundary": ["Where the {qty} matches the cap precisely, it is {incl_test} the cap."],
  "exception": ["Cases marked {status} are released from {target}.",
                "For any case marked {status}, {target} is waived."],
  "prerequisite": ["No file is opened until the requester has supplied {prereq}.",
                   "Having {prereq} in place is a precondition."],
  "authorization": ["Sign-off by the {role} is needed.",
                    "The {role} has to endorse the {item}."],
  "temporal": ["The {item} has to be lodged no later than {days} days from {event}.",
               "The filing window closes {days} days following {event}."],
  "negation": ["Anyone categorised as {group} is barred from making a {item}.",
               "The {item} is closed to anyone categorised as {group}."],
  "conjunctive": ["Submit {doc1} together with {doc2}.",
                  "The pair of {doc1} plus {doc2} has to be on file."]}}

PHRASES["dev2"] = {
  "rule": ["A {item} can go ahead if it satisfies everything set out here.",
           "We accept a {item} so long as it complies with this text in full."],
  "threshold": ["Keep the {qty} to {limit} {unit} or less.",
                "The ceiling for the {qty} stands at {limit} {unit}."],
  "boundary": ["If the {qty} lands right on the ceiling, treat it as {incl_dev2}."],
  "exception": ["{status} cases do not have to follow {target}.",
                "We set aside {target} for {status} cases."],
  "prerequisite": ["Start only after {prereq} has been handed over.",
                   "Each requester needs {prereq} beforehand."],
  "authorization": ["The {role} has to give the go-ahead.",
                    "Nothing proceeds unless the {role} says yes."],
  "temporal": ["Send the {item} in no more than {days} days after {event}.",
               "The time allowance is {days} days counted from {event}."],
  "negation": ["We never accept a {item} from a requester listed as {group}.",
               "A requester listed as {group} is ruled out."],
  "conjunctive": ["Include {doc1} and also {doc2}; one alone is not enough.",
                  "{doc1} and {doc2} are each needed, not just one of them."]}

PHRASES["test2"] = {
  "rule": ["Green light for any {item} that ticks every box in this guide.",
           "A {item} gets a yes when nothing in this guide stands against it."],
  "threshold": ["{limit} {unit} is the top figure for the {qty}.",
                "Anyone asking for a {qty} over {limit} {unit} is turned away."],
  "boundary": ["Hitting the top figure for the {qty} exactly counts as {incl_test2}."],
  "exception": ["{status} situations get a free pass on {target}.",
                "Ignore {target} whenever the situation is {status}."],
  "prerequisite": ["Without {prereq} from the requester, the process stays on hold.",
                   "Make sure the requester already holds {prereq}."],
  "authorization": ["Get the {role} to agree to the {item}.",
                    "It takes a yes from the {role} to go further."],
  "temporal": ["After {event}, you have {days} days to get the {item} in.",
               "The cut-off day falls {days} days past {event}."],
  "negation": ["Turn down any {item} coming from someone in the {group} category.",
               "Someone in the {group} category has no right to a {item}."],
  "conjunctive": ["Put {doc1} in the file, along with {doc2}.",
                  "Missing either {doc1} or {doc2} makes the file incomplete."]}

# Neutral clauses. Some deliberately contain numbers or cue-like words, but none affects f*.
_TOPIC = ["archive", "help desk", "records team", "audit office", "training portal", "policy library",
          "service desk", "reporting dashboard", "staff newsletter", "document register"]
_DISTRACT = ["The {t} is open on weekdays and can answer general questions.",
             "Copies of this document are kept by the {t} for {n} years.",
             "The {t} publishes a summary of activity every {n} months.",
             "Feedback about the wording of this document can be sent to the {t}.",
             "The {t} was reorganised recently, but its contact details did not change.",
             "The {t} uses a standard template with {n} sections for its own notes."]


NEUTRAL = {"dev": _DISTRACT, "test": _DISTRACT, "dev2": [
    "Questions about using the {t} can be raised at any time.",
    "The {t} shares news and tips {n} times a year.",
    "A short history of the {t} appears in appendix {n}.",
    "People usually find the {t} helpful when they are new.",
    "The {t} moved to a new building some time ago.",
    "Formatting of this text follows the style used by the {t}."],
 "test2": ["Maps showing where to find the {t} hang near the entrance.",
           "Colleagues in the {t} meet {n} times each quarter to swap ideas.",
           "An earlier edition of this guide was written by the {t}.",
           "The {t} welcomes suggestions about its web pages.",
           "Roughly {n} people work in the {t}.",
           "A glossary prepared by the {t} explains common abbreviations."]}


def distractors(rng, n, pset="dev"):
    pool = [(t, d) for t in _TOPIC for d in NEUTRAL[pset]]
    return [d.format(t=t, n=rng.choice([2, 3, 5, 7])) for t, d in rng.sample(pool, n)]
