"""Run AR-12 agent roles with the Arena Hermes transport and role prompts."""

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from evaluator.client import search_readiness
from evaluator.reliability import request_timeout
from evaluator.search import Journal

from case.agents import hermes_runtime as runtime
from case.agents.private_status import private_status, wait_private
from case.agents.reproducibility import (
    campaign_seed,
    derived_seed,
    pin_settings,
    process_environment,
    seed_libraries,
)
from case.agents.usage import UsageLog

ROOT = Path(__file__).resolve().parents[2]
ARENA = ROOT / "arena"
ROLES = ("prepare", "orchestrator", "researcher", "reviewer")


def prompt_for(role, campaign, assignment, journal_path=None, private=None, train_url=None, public_url=None):
    """Собирает инструкции роли, условия кампании и разрешённые адреса оценщиков."""
    documents = [ARENA / "prompts" / f"{role}.md"]
    if role == "orchestrator":
        documents.insert(0, ARENA / "prompts/start.md")
    documents.extend([
        ARENA / "common/research-protocol.md",
        ARENA / "common/search-history.md",
        ARENA / "common/isolation.md",
        ROOT / "case/README.md",
        campaign / "campaign.md",
    ])
    sections = [f"Campaign directory: {campaign}\nRole: {role}\nAssignment: {assignment}"]
    sections.append(f"Canonical shared journal: {journal_path}")
    sections.append("Campaign runtime configuration:\n" + (campaign / "runtime.json").read_text())
    if train_url:
        sections.append(
            f"Train URL: {train_url}; token file: /run/arena/train-token. "
            "Training data: /workspace/data/train.jsonl. Use "
            "/workspace/data/evaluation.arena.jsonl as --train-data for Arena train submit. "
            "Prepared packages: /workspace/baselines. Use /opt/arena/.venv/bin/python "
            "for evaluator modules and /opt/ar12/.venv/bin/python for training."
        )
        metric = json.loads((campaign / "metric/metric.json").read_text(encoding="utf-8"))
        if metric["version"] in {"ar12-f1-v1", "ar12-f1-latency-v2", "ar12-f1-latency-v3",
                                 "ar12-f1-latency-v4", "ar12-f1-latency-v5"}:
            minimum_throughput = metric["aggregation"]["argv"][-1]
            latency_limit = 3 if metric['version'] == 'ar12-f1-latency-v5' else 5
            sections.append(
                "After collecting a train result, report its diagnostics with "
                f"python {campaign / 'metric/score.py'} --train-report {minimum_throughput} "
                "< train-result.json. Report F1, TPR, FPR, recall, precision, p99, "
                "throughput and gate statuses. "
                + ("Use F1 to compare candidates." if metric['version'] == 'ar12-f1-v1' else
                   f"Report score separately from raw F1. Use exactly score = F1 * exp(-max(p99_ms - {latency_limit}, 0)). "
                   "Latency is p99 in milliseconds, including preprocessing and all cascade stages. "
                   "Throughput is diagnostic only and never changes score or candidate eligibility. "
                   "Benchmark every proposed change and report p99_ms, latency_penalty and throughput in reviews. "
                   "Use solve.py::load_classifier() returning a callable predict(text)->0/1. The trusted "
                   + (("versioned runner measures performance only once on train: "
                       "5 synthetic warmup calls and 100 measured calls on fixed train messages. "
                       "Public/private reuse this trusted profile and never remeasure latency. "
                       "F1 uses every example of the evaluated split. Never self-report timings. "
                       + ("With ar12-persistent-train-v1, the model stays loaded for the entire split; "
                          "train benchmark and quality share one container. Predictions must not depend "
                          "on the order or number of previous messages. "
                          if metric["version"] in {"ar12-f1-latency-v4", "ar12-f1-latency-v5"} else ""))
                      if metric['version'] in {'ar12-f1-latency-v3', 'ar12-f1-latency-v4', 'ar12-f1-latency-v5'} else
                   ("ar12-warm-ipc-v1 runner loads once, warms up on 500 synthetic messages with lengths "
                   "sampled uniformly from 75 to 172 characters (train p50-p80, seed 42) and times the "
                   "full prediction externally, including preprocessing and IPC. Never self-report timings. ")) +
                   "Compare candidates by the latency-adjusted score. Do not add hard speed gates or score bands.")
            )
    if public_url:
        sections.append(
            f"Public URL: {public_url}; token file: /run/arena/public-token. "
            "For reviewed candidates, pack one frozen snapshot per public submission. "
            "Record public start and terminal result in evaluator.search with split public, "
            "the configured release conditions and only the aggregate score or failure. "
            "The Python round controller evaluates every approved candidate on public after "
            "all researchers finish and before planning the next hypotheses. Never postpone "
            "public evaluation until top-K finalist selection."
        )
    sections.append(
        "For each new proposal record elapsed preparation seconds and actual model usage "
        "attributable to that proposal. If usage is unavailable or partial, use "
        "--tokens-incomplete. Record failed proposals too. Use variant- IDs for newly "
        "proposed solutions so the cost report can distinguish them from baselines."
    )
    if private:
        sections.append("Private submit access and exact finalist counts:\n" + json.dumps(private))
    else:
        sections.append("This pilot has empty private. Finalize the selected snapshot in the journal.")
    for document in documents:
        sections.append(f"Source: {document}\n{document.read_text(encoding='utf-8')}")
    sections.append(
        "Use evaluator.search and evaluator.train as tools. All directions use the same "
        "canonical journal. Start every delegated prompt with ARENA_ROLE: researcher or "
        "ARENA_ROLE: reviewer on line one and ARENA_TASK: candidate-id on line two. "
        "For each delegated researcher pass arena/prompts/researcher.md "
        "and the campaign, scope and quota. For independent review pass "
        "arena/prompts/reviewer.md and the exact snapshot. Read the referenced common files. "
        "Store claims, findings and reviews in the campaign board. Use isolated worktrees. "
        "The operator's preparation and private services run outside your workspace. "
        "Use only configured model access. Do not execute operator deploy commands."
    )
    if role == 'reviewer':
        sections.append(
            'This review is read-only. Use read_file and search_files only. Do not execute '
            'or import candidate code, run checks, write reports, submit evaluations or delegate. '
            'Read saved evidence and return your verdict with reasons; the controller owns artifact persistence.'
        )
    return "\n\n".join(sections)


def run_role(factory, prompt, role, journal=None, read_private=None, check=lambda: None, rounds=None):
    """Выполняет роль Hermes и продолжает поиск до подтверждённой финализации."""
    if role == 'orchestrator' and journal is None:
        raise ValueError('Orchestrator requires the canonical journal')
    previous = journal.status() if journal else {}
    if role == "orchestrator" and previous["finalization"] and not previous["running"]:
        complete = not previous["remaining_proposals"] or previous["stopped"]
        if complete and (read_private is None or wait_private(
            read_private(), previous, read_private, time.sleep
        )):
            return {"completed": True, "final_response": "Campaign already finalized"}
    if role == 'orchestrator' and rounds is not None and not previous['finalization']:
        assert journal is not None
        feedback = rounds.run()
        previous = journal.status()
        if previous['running'] or (previous['remaining_proposals'] and not previous['stopped']):
            raise RuntimeError('Research rounds are incomplete; finalization is forbidden')
        prompt += (
            '\n\nThe Python controller has completed synchronous research rounds. '
            'Your only task now is to select reviewed finalists, write the report, finalize '
            'the exact snapshots in the journal and submit private if configured. '
            'Do not propose hypotheses, delegate research or start train/public checks. '
            'All eligible candidates have already been evaluated on public, including weak '
            'train candidates. Use these public scores in finalist selection:\n'
            + json.dumps(feedback, ensure_ascii=False)
        )
    elif role == 'orchestrator' and rounds is not None:
        prompt += (
            '\n\nSearch is already finalized. Do not run research rounds, evaluations or '
            'replace the finalist selection. Resume submission of the existing frozen batch '
            'to private and wait for status only.'
        )
    agent = factory()
    if role == 'researcher':
        tool = getattr(agent, '_ar12_seeded_tool', None)
        if not isinstance(tool, str):
            agent.close()
            raise RuntimeError('Researchers require a controller-owned seeded execution tool')
        prompt += (
            f'\nUse {tool} to execute Python with the assigned seed. '
            'Pass argv=["script.py", ...], ["-m", "module", ...] or ["-c", "code"]. '
            'Do not include an interpreter or shell prefix. Terminal execution is disabled.'
        )
    history = None
    idle = 0
    try:
        while True:
            result = agent.run_conversation(
                prompt,
                system_message="Follow the supplied Arena role, campaign and access boundaries.",
                conversation_history=history,
            )
            check()
            if result.get("failed") or not result.get("completed"):
                raise RuntimeError("Hermes turn failed; campaign remains incomplete")
            if role != "orchestrator":
                return result
            assert journal is not None
            status = journal.status()
            complete = status["finalization"] and not status["running"] and (
                status["stopped"] or not status["remaining_proposals"]
            )
            if complete:
                if read_private is None:
                    return result
                if wait_private(read_private(), status, read_private, time.sleep):
                    return result
            # Ограничиваем повторные ходы при неизменном журнале, чтобы не расходовать токены на опрос.
            replayed = getattr(agent, '_ar12_checkpoint_replayed', False) is True
            idle = 0 if replayed else (idle + 1 if status == previous else 0)
            if idle >= 2:
                raise RuntimeError("Two turns made no journal progress; inspect saved agent result")
            history = result.get("messages")
            if not history:
                raise RuntimeError("Hermes returned no conversation history")
            prompt = (
                "Continue the campaign under its existing conditions. Current journal status: "
                + json.dumps(status)
                + ". Honor stop requests. Collect pending results, review snapshots and finalize "
                "when authorized. If private is configured, submit the frozen batch and wait "
                "only for status. Never read private scores."
            )
            previous = status
    finally:
        agent.close()


def main():
    """Проверяет готовность кампании и запускает выбранную роль с учётом ресурсов."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--credentials-file", type=Path, required=True)
    parser.add_argument("--assignment", default="Execute the configured campaign role")
    parser.add_argument("--journal", type=Path)
    parser.add_argument("--train-url")
    parser.add_argument("--public-url")
    parser.add_argument("--private-config", type=Path)
    parser.add_argument('--round-size', type=int, default=3)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    config = json.loads((campaign / "runtime.json").read_text())
    seed = campaign_seed(config)
    if os.environ.get('PYTHONHASHSEED') != str(seed):
        os.execve(sys.executable, [sys.executable, '-m', 'case.agents.run', *sys.argv[1:]],
                  process_environment(seed))
    os.environ.update(process_environment(seed))
    seed_libraries(seed)
    access = runtime.credentials(args.credentials_file)
    model = config["research_model"]
    if access.get("model") != model:
        raise ValueError("Model credentials differ from the campaign model")
    journal = Journal(args.journal) if args.journal else None
    if args.role == "orchestrator":
        if journal is None:
            raise ValueError("Orchestrator requires the canonical journal")
        preparation = json.loads((campaign / ".run/preparation.json").read_text())
        if preparation.get("state") != "ready":
            raise ValueError("Complete campaign preparation before search")
        if (preparation.get('seed', seed) != seed
                or ('seed' in config and 'seed' not in preparation)):
            raise ValueError('Preparation seed differs or is untracked; prepare a separate seeded campaign')
    read_private = None
    private = None
    if args.role == "orchestrator" and config.get("private_required", True) and not args.private_config:
        raise ValueError("This campaign requires configured private access before search")
    if args.role == "orchestrator" and config.get("public_required") and not args.public_url:
        raise ValueError("This campaign requires configured public access before search")
    if args.private_config:
        if journal is None:
            raise ValueError("Private access requires the canonical journal")
        private = json.loads(args.private_config.read_text())
        # Проверяем условия закрытой серии до первого модельного хода.
        search_readiness(private["url"], Path(private["token_file"]), require_campaign=True,
                         max_solutions=journal.status()["max_solutions"],
                         finalists=private["finalists"], output_count=private["output_count"],
                         release_id=config["release_id"])
        read_private = lambda: private_status(private["url"], Path(private["token_file"]))
    home = Path(os.environ.get("HERMES_HOME", "/tmp/ar12-hermes"))
    runtime.prepare_home(home, model)
    timeout = access.get("model_request_timeout", request_timeout(access.get("model_timeout", 21600)))
    output = campaign / "board" / "agent-runs"
    output.mkdir(parents=True, exist_ok=True)
    record = output / f"{args.role}-{time.time_ns()}.json"
    record.write_text(json.dumps({"state": "running", "role": args.role, "model": model}))
    usage_log = UsageLog(record.with_suffix(".usage.jsonl"))
    state = runtime.install(
        access["model_base_url"], model, timeout, access.get("api_key", "arena"),
        usage_log=usage_log,
        seed=seed,
        trace_run_id=record.stem,
    )
    from run_agent import AIAgent  # pyright: ignore[reportMissingImports]  # Provided by the Hermes image.

    def create_agent(*, role=args.role, task=args.assignment, cwd=ROOT, toolsets=None):
        """Создаёт агента с фиксированной моделью и меткой для раздельного учёта вызовов."""
        execution = None
        if role == 'reviewer':
            toolsets = ['file']
        if role == 'researcher':
            from tools.registry import registry  # pyright: ignore[reportMissingImports]

            from case.agents.seeded_execution import SeededExecution
            if Path(cwd) == ROOT:
                cwd = campaign / 'work' / f'researcher-{derived_seed(seed, role, task):08x}'
                cwd.mkdir(parents=True, exist_ok=True)
            execution = SeededExecution(Path(cwd), derived_seed(seed, role, task))
            execution.wait_for_active()
            toolsets = ['file', execution.register(registry)]
        agent = AIAgent(
            model=model, base_url=runtime.CONFIG_BASE_URL, api_key="arena", provider="custom",
            api_mode="chat_completions", reasoning_config={"enabled": True, "effort": "max"},
            enabled_toolsets=toolsets if toolsets is not None else ["terminal", "file", "delegation", "todo"],
            max_iterations=10000,
            cwd=str(cwd), skip_memory=True, skip_background_review=True,
            skip_context_files=True, save_trajectories=False, quiet_mode=True,
        )
        agent._ar12_usage_label = (role, task)
        if role == 'reviewer':
            from case.agents.review_access import restrict_review
            try:
                restrict_review(agent)
            except BaseException:
                agent.close()
                raise
        if execution is not None:
            from case.agents.seeded_execution import restrict_execution
            restrict_execution(agent, execution.name)
        from case.agents.checkpoints import ConversationCheckpoint
        directory = (campaign / 'board/agent-state' / role / f'{derived_seed(seed, role, task):08x}'
                     if Path(cwd) == ROOT else Path(cwd) / 'agent-state' / role)
        checkpoint = ConversationCheckpoint(directory, {
            'schema_version': 1, 'role': role, 'task': task, 'model': model, 'seed': seed,
            'conditions': {key: config.get(key) for key in
                           ('release_id', 'conditions_id', 'dataset_id', 'public_dataset_id')},
        }, task_directory=Path(cwd))
        checkpoint.install(agent)
        return agent

    prompt = prompt_for(args.role, campaign, args.assignment, args.journal, private, args.train_url,
                        args.public_url)
    rounds = None
    if args.role == 'orchestrator' and args.public_url:
        from case.agents.round_runtime import CampaignRounds
        rounds = CampaignRounds(
            campaign=campaign, journal=journal, config=config, factory=create_agent,
            model=model, prompt=prompt, train_url=args.train_url, public_url=args.public_url,
            check=state.check, round_size=args.round_size,
        )
    from case.agents.rounds import search_lock

    try:
        with search_lock(campaign / 'board/rounds') if args.role == 'orchestrator' else nullcontext():
            if args.role == 'orchestrator':
                pin_settings(campaign / 'board', {
                    'contract': 'ar12-seed-v1', 'seed': seed, 'model': model,
                    'round_size': args.round_size, 'temperature': 0, 'top_p': 1, 'threads': 1,
                    'warmup_seed': 42, 'latency': 'measured', 'llm_determinism': 'provider_dependent',
                    'conditions': {key: config.get(key) for key in
                                   ('release_id', 'conditions_id', 'dataset_id', 'public_dataset_id')},
                })
            finalizer = (lambda: create_agent(toolsets=['terminal', 'file', 'todo'])) if rounds else create_agent
            result = run_role(finalizer, prompt, args.role, journal, read_private, state.check,
                              rounds=rounds)
    except Exception:
        record.write_text(json.dumps({"state": "failed", "role": args.role, "model": model}))
        raise
    record.write_text(json.dumps({"state": "complete", "role": args.role, "model": model,
                                  "final_response": result.get("final_response", "")}, ensure_ascii=False))
    print(json.dumps({"answer": result.get("final_response", "")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
