# Matching ratings rubric

How `matching_students.jsonl` is rated. One rating per student × listing, judged from
the listing text and the student's `student` note only, never from the ranker's output.

**0 = not a fit** if any of these holds:
- the student is not eligible as the listing states it (degree level, branch, graduation
  year, or no longer a student by the listing's dates);
- it breaks a hard constraint: on-site (even partly) for a remote-only student; stated
  pay entirely below their minimum; dates or duration that cannot fit their window
  (e.g. 6 months full-time for a summer-only student, "immediate start" for summer);
- the work is outside the student's area (e.g. web development for an ML student).

**2 = great fit**: the work matches the student's area and skills, they clearly meet
every stated requirement, and pay, dates and location are all stated and acceptable.

**1 = okay fit**: everything else that is in the student's broad area, including:
- adjacent topic (general deep learning for an LLM-focused student);
- a requirement the student may not meet (e.g. "0.5-2 years of ML experience",
  "Bachelors in Computer Science" for an IT student);
- pay or duration not stated when the student has a minimum or a fixed window;
- pay range only partly above their minimum;
- a thin or unusual description (QuickHyre's part-time role at full-time pay) is capped at 1.

Review history: drafted and checked twice by the coding assistant against this rubric,
then accepted by the project owner (2026-12-10). Rows record this as
`"labelled_by": "assistant-draft"`, `"reviewed": true`, `"reviewed_by": "project owner"`.
