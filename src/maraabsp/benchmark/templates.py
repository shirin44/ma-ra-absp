"""Families and surface phrasings.
  dev   train/dev/calibration families; the lexical cues were written from this set
  test  test families; SEEN (its extractor results were inspected). Frozen, never edited or tuned on
  dev2  develops the semantic extractor (train and dev families only)
  test3 new phrasings and distractors for the exploratory studies X3 and X4 (written after H2 was seen)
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


# ------------------------------------------------------------------ exploratory studies X1, X3 and X4
# Two families written after the H2 results were seen. They are in no split, so no earlier data or model used them.
NEW_FAMILIES = {
 "vehicle_booking": fam("vehicle booking", "trip distance", "km", [150, 300, 500, 800],
    ["emergency relief", "official delegation"], ["learner driver", "temporary staff member"],
    ["fleet manager", "transport officer"], ["a signed driver declaration", "proof of insurance"],
    [("a trip form", "a vehicle checklist")], "the booking notice"),
 "training_sponsorship": fam("training sponsorship request", "course fee", "NZD", [400, 900, 1500, 3000],
    ["critical skills programme", "regulatory certification"], ["short-term contractor", "agency worker"],
    ["learning manager", "programme director"], ["a course outline", "a supervisor statement"],
    [("an enrolment form", "a cost breakdown")], "the course announcement"),
}
FAMILIES.update(NEW_FAMILIES)
TARGET["test3"] = {"threshold": "the upper bound on the {qty}", "prerequisite": "the demand for {prereq}",
                   "temporal": "the closing date"}
PHRASES["test3"] = {
  "rule": ["Approval of a {item} follows once every requirement for it is met.",
           "Each {item} is cleared when it meets all the requirements set for it."],
  "threshold": ["The {qty} may reach {limit} {unit} but go no higher.",
                "The upper bound on the {qty} is {limit} {unit}."],
  "boundary": ["A {qty} sitting at the upper bound itself counts as {incl_test3}."],
  "exception": ["A case tagged {status} is free of {target}.",
                "Set aside {target} in any case tagged {status}."],
  "prerequisite": ["The requester should already have {prereq} on record.",
                   "Check that {prereq} is on record for the requester before going on."],
  "authorization": ["The {role} must countersign the {item}.",
                    "A countersignature from the {role} completes the {item}."],
  "temporal": ["Lodge the {item} by day {days} after {event}.",
               "The closing date comes {days} days after {event}."],
  "negation": ["Refuse each {item} from people recorded as {group}.",
               "People recorded as {group} are shut out of making a {item}."],
  "conjunctive": ["Supply {doc1} and {doc2} at the same time.",
                  "The file is complete only with {doc1} plus {doc2}."]}
NEUTRAL["test3"] = ["The {t} keeps a noticeboard near the main entrance.",
                    "New members of the {t} receive a welcome pack.",
                    "The {t} usually answers letters in {n} weeks.",
                    "A photograph of the {t} is printed on page {n}.",
                    "The {t} was given its present name {n} years ago.",
                    "Visitors often thank the {t} for its patience."]

# X1: longer clauses. Off-topic rules use realistic policy wording and cue words, but each one names another kind of
# request and says "only", so none affects f* for the request being decided.
OTHER_REQUESTS = ["parking permit", "meeting room booking", "library loan", "locker rental", "courier collection",
                  "print order", "catering order", "poster display", "bicycle storage pass", "newsletter listing",
                  "photography booking", "guest lecture listing", "archive viewing", "furniture repair job",
                  "plant care visit", "key replacement", "lost property claim", "recycling collection",
                  "music room booking", "noticeboard posting", "survey listing", "name badge order",
                  "exhibition stand", "garden plot"]
OFFTOPIC = [
    "For a {o} only, the applicant must give the coordinator at least {n} working days of notice.",
    "For a {o} only, the fee must not exceed {m} credits unless the estates coordinator agrees to a higher amount.",
    "For a {o} only, written approval from the estates coordinator is required before any arrangements are made.",
    "For a {o} only, applicants who have missed {n} earlier appointments cannot apply again in the same term.",
    "For a {o} only, both a contact number and a preferred time must be included with the application form.",
    "For a {o} only, the usual waiting period does not apply if the applicant has a registered accessibility need.",
    "For a {o} only, changes must be made within {n} days of confirmation, using the online form.",
    "For a {o} only, the maximum duration is {m} minutes, including any time needed to set up and clear away.",
    "For a {o} only, an orientation session must be completed before the first application can be considered.",
    "For a {o} only, cancellations are not permitted after the coordinator has confirmed the arrangements.",
    "For a {o} only, the coordinator may ask for a deposit of {m} credits, which is returned when the service ends.",
    "For a {o} only, repeat applications are limited to {n} in each quarter, except during the summer period.",
    "For a {o} only, a second contact person is required whenever the service takes place outside normal hours.",
    "For a {o} only, unused allocations expire after {m} days and are then offered to other applicants."]
OFFICES = ["records office", "facilities team", "communications unit", "planning group", "quality team",
           "community office", "heritage unit", "library service", "design studio", "events team"]
ADMIN = [
    "The {u} reviews the layout of this document every {n} years and records each change in a public register.",
    "Definitions in the glossary are provided by the {u} to help readers and do not add requirements.",
    "The {u} was formed by joining {n} smaller groups, and its history is described in the annual report.",
    "Summaries prepared by the {u} are for information only and do not change any decision in this document.",
    "The {u} thanks the {n} volunteers who commented on the wording of earlier editions of this document.",
    "Staff in the {u} can explain how this document is organised, but they do not decide individual cases.",
    "An archive of earlier editions is kept by the {u} in {n} formats for people interested in its history.",
    "The {u} publishes general statistics about its own activities, with personal details removed beforehand.",
    "Training events held by the {u} are open to everyone, and their slides are posted online afterwards.",
    "The {u} uses numbered headings so that readers can move between the {n} main parts of its guides.",
    "Translations are prepared by the {u} over several weeks and are checked by experienced readers.",
    "The {u} collects suggestions about accessibility and discusses them at a meeting held every {n} months."]


def long_distractors(rng, n_words, pset):
    """About n_words of distractor text (whole clauses, no repeats): half off-topic rules, half administrative text."""
    off = [t.format(o=o, n=rng.choice([2, 3, 4, 5]), m=rng.choice([20, 40, 60, 90])) for o in OTHER_REQUESTS for t in OFFTOPIC]
    adm = [t.format(u=u, n=rng.choice([2, 3, 4, 5])) for u in OFFICES for t in ADMIN]
    adm += [d.format(t=t, n=rng.choice([2, 3, 5, 7])) for t in _TOPIC for d in NEUTRAL[pset]]
    rng.shuffle(off)
    rng.shuffle(adm)
    out, words = [], 0
    while words < n_words:
        for pool in (off, adm):
            if words < n_words:
                out.append(pool.pop())
                words += len(out[-1].split())
    return out
