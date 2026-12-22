// Single source for product and trust facts used across pages.
// Every entry is taken from RITON's published FAQ, Privacy Policy or DPA as captured on
// 2026-12-21 (docs/research/raw/2026-12-21_legal.txt, docs/research/product-claim-ledger.md).
// Do not strengthen wording here. Privacy copy needs owner + legal sign-off before launch.

export const contact = {
  email: 'hello@riton.co.uk',
  signIn: 'https://app.riton.co.uk/auth',
  legal: 'https://riton.co.uk/legal',
  operator: 'NexusKCG Ltd',
};

export const offer = {
  // Current offer per riton.co.uk on 2026-12-21. The £500 pilot is withdrawn — never reference it.
  headline: '40% off your first commitment',
  launch: 'Real launch: January 2027',
  cohort: 'RITON is onboarding its first cohort of UK companies.',
};

// What is stored, per Privacy Policy §2.2 (employees) and §2.1 (company administrators).
export const storedAboutEmployees = {
  identity: ['Work email address (to sign you in)', 'Team name', 'Seniority level'],
  submission: ['What you wrote', 'A mood rating', 'A category', 'A timestamp'],
};
export const storedAboutAdmins = [
  'Name, work email and job title',
  'Company name and billing contact details',
  'IP address and login timestamps',
];

// DPA Schedule 2 — retention periods (subset relevant to the public).
export const retention: [string, string][] = [
  ['What employees write', '12 months from submission, then automatically deleted'],
  ['Team, seniority, category and mood attached to a submission', '12 months from submission, then automatically deleted'],
  ['Analysis outputs: findings, action plans, health scores, summaries', 'Length of the subscription plus 30 days'],
  ['Outcomes feed entries', 'Length of the subscription plus 30 days'],
  ['Employee account data (email, team)', 'Subscription plus 30 days, or 30 days after the account is deleted, whichever is sooner'],
  ['Rolling backups', 'Up to 30 days'],
];

// DPA Schedule 3 — sub-processors in use today (future/phase items deliberately excluded).
export const subProcessors: { name: string; role: string; where: string }[] = [
  { name: 'Supabase', role: 'Database, storage and sign-in', where: 'Data stored in UK and EU data centres' },
  {
    name: 'Anthropic',
    role: 'AI analysis of submission content',
    where: 'United States. RITON’s DPA states that names and email addresses are not included and that Anthropic does not keep the content after processing',
  },
];
