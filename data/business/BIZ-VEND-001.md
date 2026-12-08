---
doc_id: BIZ-VEND-001
title: Vendor Onboarding Process
domain: business
version: 1
authority: official
effective_date: 2025-04-01
---
# Vendor Onboarding Process

A vendor is any external company that supplies software, services or staff to Acme Platform. No vendor may be paid, given system access or sent data until onboarding is complete. This document describes the business steps; the security and privacy risk rules are in SEC-POL-008.

## Steps
1. **Sponsor**: an employee at manager level or above names themselves as the vendor sponsor in the approval portal and states the business need.
2. **Spend approval**: obtain the approvals required for the contract value in BIZ-APPR-001. A software purchase above 10,000 EUR needs the department head and the Finance Director.
3. **Risk tiering**: Security assigns the vendor a risk tier (Critical, High, Standard) following SEC-POL-008. This takes up to 5 working days.
4. **Due diligence**: the vendor completes the security questionnaire. Critical and High vendors must provide a current SOC 2 Type II report or an ISO 27001 certificate.
5. **Data protection**: if the vendor will process personal data, a data processing agreement (DPA) is signed first and the DPO screens the processing (CMP-DPIA-001).
6. **Legal and commercial**: Legal reviews the contract, including the exit clause and the liability cap; Procurement checks at least two quotes above 10,000 EUR.
7. **Finance setup**: Finance creates the vendor record with bank details verified by a call-back to a known number, never to a number in an e-mail.
8. **Access**: only after steps 1 to 7 does IT grant access, under the rules of SEC-POL-004.

## Timelines
A standard vendor takes about 10 working days. A Critical vendor, for example one that would hold payment data for `payment-gateway`, takes 20 to 30 working days. Start early; urgency does not shorten due diligence.

## Annual review
The sponsor and Security review every Critical and High vendor once a year, and Standard vendors every 2 years. A vendor with a security incident is reviewed immediately.

## Offboarding
When the contract ends, the sponsor asks IT to remove access within 24 hours and asks the vendor to confirm in writing the deletion of Acme Platform data within 30 days.

## Records
The vendor file (contract, questionnaire, reports, DPA, approvals) is kept for 7 years after the contract ends.
