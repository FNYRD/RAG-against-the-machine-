# Hybrid study-and-build method (user decision, 2026-12-18)

Origin: extra block "docker y frontend" (React + Vite page with an intro video, then Docker). The user does not master the topics, so the work agent mixes study phases with build phases.

Purpose: keep this method on record to adapt it into the kiron skill later (a variant of the work agent flow, row 5 of `workflow`).

## When to use it

The user does not master the topic of the block (new tools, new language, new area).

## Flow

1. Goal first. Define with the user a non-technical (or barely technical) goal: the concrete result they want to see. No technical design yet.
2. Phases. Split the work into phases. The user chooses the order. Each phase builds one thing that can be seen or tested (a function, a page, a part of a page).
3. Theory before each piece. Before building a piece, explain how it is built: only what is needed for the goal, no more. Use a concrete case, then the mechanism.
4. Reinforcement. After the explanation, ask a few short questions to check the user understood. If they ask, redo the explanation in a fresh session (partial grasp is accepted and deepened later).
5. The user decides, the agent helps to improve and to clear doubts. The agent does not move ahead of the phase the user chose.
6. The build cycle for each piece:
   - f1. One single piece at a time.
   - f2. If a decision is missing, ask before writing.
   - f3. Write the piece in its file.
   - f4. Test it with real cases.
   - f5. Give the path, what it does, the cases tested and the approval question.
   - f6. The user reads and asks doubts; answer each one.
   - f7. If the user asks a change, apply it and say where.
   - f8. When the user approves, save it in the block and go to the next piece.
7. Docker or packaging goes last, after the pieces work alone.

## Lessons from the first use

1. The agent proposed the whole block (name, definition, six phases) at once. The user preferred to start with one concrete phase (intro video, then the three options) and to approve the name and definition later.
2. The block row is created in `blocks` only after name and definition are agreed.
3. Study sessions can end with the explanation only; the practice moves to the next session (pending 195).
