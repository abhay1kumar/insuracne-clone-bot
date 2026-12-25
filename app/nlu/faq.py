"""FAQ knowledge base.

Common insurance questions, written for the fictional brands: every address, fax number
and email below is FAKE.
Placeholders: {brand} {website}
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from app.nlu.patterns import norm

FAX = "five five five, zero one nine zero"
MAIL = "P O Box one two three four, Springfield, Illinois six two seven zero one"


@dataclass(frozen=True)
class Faq:
    id: str
    question: str
    alternates: tuple[str, ...]
    answer: str


FAQS: list[Faq] = [
    Faq("ub04", "What is a UB04?", ("What is an itemized bill?", "Why does my insurance company need a UB-04?",
                                     "Where do I get an itemized bill?"),
        "A U B zero four is a standardized hospital billing form used for insurance claims. It gives a summary of "
        "your hospital stay, including the dates of treatment, the types of services and charges, the diagnosis "
        "being treated, and the provider's name and address. If you need a copy, please contact the hospital's "
        "billing department directly."),
    Faq("email_change", "How do I change my email address?", ("I need to change my email address.", "I need to update my email address."),
        "You can update your email address by logging into the Customer Portal. Visit {website} and select Customer "
        "Portal from the top navigation bar. Once you're logged in, hover over My Account and select My Profile. If "
        "you're unable to make the change in the portal, please connect with a live representative."),
    Faq("address_change", "How do I change my address?", ("I need to change my address listed", "update my mailing address"),
        "You can update your address by logging into the Customer Portal. Visit {website} and select Customer Portal "
        "from the top navigation bar. Once you're logged in, hover over My Account and select My Profile. If you're "
        "unable to make the change in the portal, please connect with a live representative."),
    Faq("beneficiary", "How do I change my beneficiary?", ("I need to change my beneficiary.",),
        "To change your beneficiary, the policy owner must complete and sign a Beneficiary Change Form. You can "
        "download the form from the Customer Portal at {website} by choosing Download Forms. After signing, send it "
        "to our Policy Owner Service department by fax to " + FAX + ", or by mail to " + MAIL + "."),
    Faq("id_card", "How do I request an ID card?", ("How do I download my ID card?", "I need my ID card.", "Where do I get my insurance card?"),
        "To get your ID card, visit {website} and open the Customer Portal at the top of the page. After you log in, "
        "you'll be on the My Coverage page. Select Download ID Card."),
    Faq("reinstate", "How do I reinstate my policy?", ("What is the reinstatement process?", "What is the reinstatement procedure?"),
        "Reinstatement timelines depend on your specific policy. To start the process, please connect with a live "
        "representative. They will provide the necessary forms and, if needed, details about the premium. Once we "
        "receive your completed documents, your request will be sent to our Underwriting department for review."),
    Faq("hours", "What are your hours of operation?", ("What are the office hours?", "When are you open?", "When do you close?"),
        "Our office is open Monday through Thursday from 7 AM to 5 PM Central Time, and Fridays from 8 AM to 12 PM."),
    Faq("file_claim", "How do I file a claim?", ("I need to file a claim.", "I need a claim form.", "How do I start a claim?",
                                                  "How do I submit my claim?", "I need to report a claim."),
        "Whether a claim form is required depends on your policy type and if the contestability period applies. You "
        "can download your claim form on the Customer Portal. Visit {website}, log in, and select Download Forms. "
        "Instructions for filing and submitting your claim are included on the form."),
    Faq("loan", "How do I request a loan?", ("How do I get a loan?", "I need to take out a loan"),
        "To request a policy loan, the policy owner must complete and sign a Loan Request Form, available under "
        "Download Forms in the Customer Portal at {website}. After signing, send it by fax to " + FAX + ", or by mail "
        "to " + MAIL + "."),
    Faq("login_help", "I need help logging into my account", ("The website won't accept my username or password",
                                                              "I'm having trouble logging in. Can someone assist me?"),
        "Okay, I can help with that. First, check your username and password. Remember, passwords are case "
        "sensitive. If you forgot your username, click Forgot your username. If you forgot your password, click "
        "Forgot your password. These options must be completed by the policy owner. If you're a new user, click "
        "Register Now to create your account. For further help, please connect with a live representative."),
    Faq("website", "What is your website name", ("Can you give your website address", "what is your website"),
        "The {brand} website is {website}."),
    Faq("claim_review_time", "How long does it take to review a claim", ("How long does it take you to pay my claim?",),
        "Claims are usually reviewed within 20 business days after we receive your documents. Please note, your "
        "policy may include a contestability period. If your claim falls within this timeframe, we may request "
        "medical records directly from your healthcare provider."),
    Faq("claim_not_listed", "I dont see my claim listed online.", ("my claim is not showing online",),
        "Claims are usually reviewed within 14 business days after we receive your documents. Please note, your "
        "policy may include a contestability period. If your claim falls within this timeframe, we may request "
        "medical records directly from your healthcare provider."),
    Faq("claim_send", "Where do I send my claim?", ("What is the claims email address?", "What is the claims mailing address?",
                                                    "What is the claims fax number?"),
        "You can fax your claim to " + FAX + ", or mail it to " + MAIL + ". You can also upload documents in the "
        "Customer Portal at {website}."),
    Faq("claim_form_mail", "How do I request a claim form to be mailed?", ("I need a claim form mailed to me",),
        "To have a claim form mailed to you, please connect with a live representative. They will confirm your "
        "information and take care of your request."),
    Faq("download_policy", "How do I download my policy?", ("Where do I go to download my policy?", "Can you help me download my policy?",
                                                            "How do I view my policy online?"),
        "To download your policy, go to {website} and choose Customer Portal at the top of the page. After logging "
        "in you'll land on the My Coverage page. Select Get Policy to download your policy."),
    Faq("billing_mode", "How do I change the billing mode?", ("I need to change my billing mode.",),
        "Billing mode changes cannot be made in the customer portal. For assistance, please connect with a live representative."),
    Faq("claim_form_required", "Do I require a claim form?", ("Is a claim form needed?",),
        "Whether a claim form is required depends on your policy type and if the contestability period applies. To "
        "confirm if a form is needed, please connect with a live representative."),
    Faq("appeal", "How do I appeal my claim?", ("My claim was incorrectly denied",),
        "To appeal a claim, please send a signed, written request. Include any additional claim facts or supporting "
        "materials that were not originally submitted. You can fax it to " + FAX + ", or mail it to " + MAIL + "."),
    Faq("banking", "How do I change my banking information?", ("I need to change my banking information.",
                                                               "How do I update the bank account for my payments?", "How do I stop my bank draft?"),
        "You can update your banking information on the Customer Portal. Visit {website}, log in, and on the My "
        "Coverage page click Update Banking Information. If you're unable to make the change in the portal, please "
        "connect with a live representative."),
    Faq("death", "How do I report the death of the insured?", ("The policyholder died. How do I report the passing?",
                                                               "The insured died. How do I report the passing?",
                                                               "My mom passed away", "My dad passed away"),
        "Our condolences for your loss. To cancel the policy and stop any bank drafts, please connect with a live "
        "representative. They will guide you through the next steps and provide the required documentation."),
]

FAQ_BY_ID = {f.id: f for f in FAQS}

# The make-payment FAQ answers only close matches of these phrases (payment wording must be exact).
PAYMENT_FAQ_PHRASES = {
    "how do i make a payment", "can i make a payment online",
    "where can i go to submit a payment", "is there a way to pay my bill online",
}
PAYMENT_FAQ_ANSWER = ("To make a one time payment, visit {website} and click the Pay a Bill button in the upper right "
                      "corner. Please note, only routing and account numbers are accepted for this transaction. If "
                      "you'd like, I can transfer you now to one of our representatives who can assist you with making "
                      "a payment. Would you like me to do that?")


def is_payment_faq(text: str) -> bool:
    t = re.sub(r"[?.!,]", "", (text or "").lower()).strip()
    t = re.sub(r"\s+", " ", t)
    # Allow near-exact matches so small speech-to-text differences
    # ("how can I make a payment") still hit the FAQ.
    return t in PAYMENT_FAQ_PHRASES or any(SequenceMatcher(None, t, q).ratio() >= 0.88 for q in PAYMENT_FAQ_PHRASES)


def render(faq: Faq, brand: str, website: str) -> str:
    return faq.answer.format(brand=brand, website=website)


def _score(a: str, b: str) -> float:
    ratio = SequenceMatcher(None, a, b).ratio()
    ta, tb = set(a.split()), set(b.split())
    overlap = len(ta & tb) / max(1, len(ta | tb))
    return max(ratio, (ratio + overlap) / 2 + 0.1 * overlap)


def match_faq(text: str, threshold: float = 0.72) -> tuple[Faq | None, float]:
    t = norm(text)
    if len(t.split()) < 2:
        return None, 0.0
    best, best_score = None, 0.0
    for faq in FAQS:
        for q in (faq.question, *faq.alternates):
            s = _score(t, norm(q))
            if s > best_score:
                best, best_score = faq, s
    return (best, best_score) if best_score >= threshold else (None, best_score)
