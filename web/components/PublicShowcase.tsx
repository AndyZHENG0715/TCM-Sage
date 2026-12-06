"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
    ArrowDown,
    ArrowRight,
    BookOpen,
    Globe2,
    LockKeyhole,
    Network,
    Play,
    Square,
} from "lucide-react";
import { useI18n } from "@/i18n/context";
import { CitationPanel } from "./CitationPanel";
import { MessageBubble } from "./MessageBubble";
import { KGViewer } from "./KGViewer";
import { streamQuery } from "@/lib/api";
import { RECORDED_EXAMPLES, recordedMessage, replayExample, setLiveAccessCode } from "@/lib/showcase";
import type { Citation, GraphCitation, Message, TextCitation } from "@/lib/types";

function firstTextCitation(example: (typeof RECORDED_EXAMPLES)[number]): TextCitation | undefined {
    return example.citations.find((citation): citation is TextCitation => citation.type === "text");
}

function passageLines(content: string): { heading?: string; body: string } {
    const lines = content.split("\n").map((line) => line.trim()).filter(Boolean);
    if (lines.length > 1) {
        return { heading: lines[0], body: lines.slice(1).join("\n") };
    }
    return { body: content.trim() };
}

function sourceBookName(source: string): string {
    const book = source.split(/\s*[—–]\s*/)[0];
    return (book ?? source).trim() || source.trim();
}

function formatGraphFact(fact: string): string {
    const match = fact.match(/^(.+?)\s*--([A-Z_]+)-->\s*(.+)$/);
    if (!match) return fact;
    return `${match[1].trim()} → ${match[3].trim()} (${match[2]})`;
}

function scrollElementIntoView(element: HTMLElement | null) {
    if (!element) return;
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    element.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
}

export function PublicShowcase() {
    const { locale, toggleLocale } = useI18n();
    const chinese = locale !== "en";
    const hant = locale === "zh-Hant";
    const copy = (en: string, hans: string, hantText: string) =>
        locale === "en" ? en : hant ? hantText : hans;

    const [selected, setSelected] = useState(RECORDED_EXAMPLES[0]);
    const [message, setMessage] = useState<Message | null>(null);
    const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
    const [busy, setBusy] = useState(false);
    const [live, setLive] = useState(false);
    const [code, setCode] = useState("");
    const [question, setQuestion] = useState("");
    const [error, setError] = useState("");
    const request = useRef<AbortController | null>(null);
    const heroRef = useRef<HTMLElement | null>(null);
    const answerRef = useRef<HTMLElement | null>(null);
    const casesRef = useRef<HTMLElement | null>(null);
    const liveFormRef = useRef<HTMLElement | null>(null);
    const codeInputRef = useRef<HTMLInputElement | null>(null);
    const citationCloseRef = useRef<HTMLButtonElement | null>(null);
    const citationTriggerRef = useRef<HTMLElement | null>(null);
    const mainRef = useRef<HTMLElement | null>(null);
    const [heroScrollTick, setHeroScrollTick] = useState(0);

    const output = message ?? recordedMessage(selected, chinese);
    const graphCitation = selected.citations.find((c) => c.type === "graph") as GraphCitation | undefined;
    const heroPassage = firstTextCitation(selected);
    const parsedPassage = heroPassage ? passageLines(heroPassage.content) : null;
    const heroSourceLabel = heroPassage ? sourceBookName(heroPassage.source) : "";

    useEffect(() => {
        if (heroScrollTick === 0 || live) return;
        scrollElementIntoView(heroRef.current);
    }, [heroScrollTick, live]);

    useEffect(() => {
        if (!live) return;
        scrollElementIntoView(liveFormRef.current);
        const id = window.setTimeout(() => codeInputRef.current?.focus(), 50);
        return () => window.clearTimeout(id);
    }, [live]);

    useEffect(() => {
        if (!activeCitation) return;
        const previous = document.activeElement as HTMLElement | null;
        citationTriggerRef.current = previous;
        const closeButton = citationCloseRef.current;
        closeButton?.focus();

        const onKeyDown = (event: KeyboardEvent) => {
            if (event.key === "Escape") {
                event.preventDefault();
                setActiveCitation(null);
            }
        };
        window.addEventListener("keydown", onKeyDown);

        const main = mainRef.current;
        if (main) main.inert = true;

        return () => {
            window.removeEventListener("keydown", onKeyDown);
            if (main) main.inert = false;
            citationTriggerRef.current?.focus?.();
        };
    }, [activeCitation]);

    const stop = () => {
        request.current?.abort();
        request.current = null;
        setBusy(false);
    };

    const enterLive = () => {
        stop();
        setLive(true);
        setMessage(null);
        setError("");
        setLiveAccessCode("");
        setActiveCitation(null);
    };

    const exitLive = () => {
        stop();
        setLive(false);
        setMessage(null);
        setError("");
        setCode("");
        setQuestion("");
        setLiveAccessCode("");
    };

    const selectCase = (example: (typeof RECORDED_EXAMPLES)[number]) => {
        setSelected(example);
        setActiveCitation(null);
        setError("");
        setLiveAccessCode("");
        setLive(false);
        setCode("");
        setQuestion("");
    };

    const replay = async (example = selected) => {
        stop();
        const controller = new AbortController();
        request.current = controller;
        selectCase(example);
        setBusy(true);
        const prepared = recordedMessage(example, chinese);
        setMessage({ ...prepared, content: "" });
        let content = "";
        for await (const part of replayExample(example, chinese, controller.signal)) {
            content += part;
            setMessage({ ...prepared, content });
        }
        if (request.current === controller) {
            setBusy(false);
            request.current = null;
        }
    };

    const askLive = async () => {
        if (!question.trim() || !code.trim() || busy) return;
        setLiveAccessCode(code);
        setError("");
        setActiveCitation(null);
        setBusy(true);
        const controller = new AbortController();
        request.current = controller;
        let next: Message = { role: "assistant", content: "", timestamp: Date.now() };
        setMessage(next);
        try {
            for await (const event of streamQuery(question.trim(), [], undefined, controller.signal)) {
                if (controller.signal.aborted) break;
                if (event.type === "text") next = { ...next, content: next.content + event.content };
                else if (event.type === "metadata") next = { ...next, citations: event.citations, verification: event.verification, citationBounds: event.citationBounds };
                else throw new Error(event.message || "Live request unavailable");
                setMessage(next);
            }
        } catch (error) {
            if (!controller.signal.aborted) {
                const hasCitations = Boolean(next.citations?.length);
                if (!next.content.trim()) {
                    setMessage({
                        ...next,
                        content: hasCitations
                            ? copy(
                                "Answer generation was interrupted. Inspect the retrieved classical excerpts below, then retry or open a recorded example.",
                                "回答生成中断。可先查看下方检索到的古籍原文，再重试或选择预录示例。",
                                "回答生成中斷。可先查看下方檢索到的古籍原文，再重試或選擇預錄示例。",
                            )
                            : copy(
                                "No answer was generated. Try again or select a recorded example.",
                                "未生成回答。请重试或选择预录示例。",
                                "未生成回答。請重試或選擇預錄示例。",
                            ),
                    });
                }
                const status = error instanceof Error ? /API Error: (\d+)/.exec(error.message)?.[1] : undefined;
                if (status === "401" || status === "403") {
                    setError(copy(
                        "That project access code was not accepted. Check the code and try again, or continue with a recorded example.",
                        "项目访问码无效。请检查后重试，或继续使用预录示例。",
                        "專案存取碼無效。請檢查後重試，或繼續使用預錄示例。",
                    ));
                } else if (status === "429") {
                    setError(copy(
                        "Live access is limited right now. Try later or open a recorded example. No paid fallback was selected.",
                        "实时访问暂时受限。可稍后重试或查看预录示例。没有自动切换到付费服务。",
                        "即時存取暫時受限。可稍後重試或查看預錄示例。沒有自動切換到付費服務。",
                    ));
                } else {
                    setError(copy(
                        hasCitations
                            ? "Live answer generation failed after retrieval. Retrieved excerpts remain below; recorded examples are still available. No paid fallback was selected."
                            : "Live access is unavailable or limited. Recorded examples remain available below; no paid fallback was selected.",
                        hasCitations
                            ? "检索后回答生成失败。下方仍保留检索原文；也可继续使用预录示例。没有自动切换到付费服务。"
                            : "实时服务暂不可用或访问被限制。可以继续使用下方预录示例；没有自动切换到付费服务。",
                        hasCitations
                            ? "檢索後回答生成失敗。下方仍保留檢索原文；也可繼續使用預錄示例。沒有自動切換到付費服務。"
                            : "即時服務暫不可用或存取被限制。可以繼續使用下方預錄示例；沒有自動切換到付費服務。",
                    ));
                }
            }
        } finally {
            if (request.current === controller) {
                setBusy(false);
                request.current = null;
            }
        }
    };

    const openPassage = () => {
        if (heroPassage) setActiveCitation(heroPassage);
    };

    const scrollToCases = () => {
        scrollElementIntoView(casesRef.current);
    };

    const languageLabel =
        locale === "en" ? "中文" : locale === "zh" ? "繁體" : "English";

    return (
        <>
            <main ref={mainRef} className="relative min-h-screen text-parchment">
                <div className="reading-grain" aria-hidden />

                <header className="relative z-20 border-b border-white/10 bg-background-dark/70 backdrop-blur-md">
                    <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-x-4 gap-y-2 px-4 py-3 sm:min-h-16 sm:px-6 sm:py-0">
                        <Link href="/" className="shrink-0 font-serif text-xl tracking-tight text-parchment sm:text-2xl">
                            TCM-Sage<span className="text-primary">.</span>
                        </Link>
                        <nav
                            aria-label={copy("Primary", "主导航", "主導航")}
                            className="flex max-w-full flex-wrap items-center justify-end gap-x-1 gap-y-1 text-[0.7rem] text-ink-mute sm:gap-x-3 sm:text-sm"
                        >
                            <Link href="/system" className="inline-flex min-h-11 items-center px-2 whitespace-nowrap transition-colors hover:text-parchment">
                                {copy("Full system", "完整系统", "完整系統")}
                            </Link>
                            <Link href="/arena" className="inline-flex min-h-11 items-center px-2 whitespace-nowrap transition-colors hover:text-parchment">
                                {copy("Evaluation", "研究记录", "研究紀錄")}
                            </Link>
                            <button
                                type="button"
                                onClick={() => {
                                    stop();
                                    setMessage(null);
                                    toggleLocale();
                                }}
                                className="inline-flex min-h-11 items-center gap-1 px-2 whitespace-nowrap transition-colors hover:text-parchment"
                                aria-label={copy("Change language", "切换语言", "切換語言")}
                            >
                                <Globe2 size={14} className="shrink-0" />
                                {languageLabel}
                            </button>
                            <button
                                type="button"
                                onClick={() => (live ? exitLive() : enterLive())}
                                className="inline-flex min-h-11 items-center gap-1 px-2 whitespace-nowrap transition-colors hover:text-parchment"
                            >
                                <LockKeyhole size={13} className="shrink-0" />
                                {live
                                    ? copy("Showcase", "回到演示", "回到演示")
                                    : (
                                        <>
                                            <span className="sm:hidden">{copy("Live", "实时", "即時")}</span>
                                            <span className="hidden sm:inline">{copy("Live preview", "实时预览", "即時預覽")}</span>
                                        </>
                                    )}
                            </button>
                        </nav>
                    </div>
                </header>

                <div className="relative z-10 mx-auto max-w-6xl px-4 pb-16 pt-6 sm:px-6 sm:pt-8">
                    {!live && heroPassage && parsedPassage ? (
                        <section ref={heroRef} className="mb-4 sm:mb-5" aria-labelledby="showcase-heading">
                            <div
                                key={selected.id}
                                className="passage-plane overflow-hidden px-4 py-6 sm:px-10 sm:py-10 lg:px-14 lg:py-12"
                            >
                                <div className="relative z-[1]">
                                    <h1 id="showcase-heading" className="animate-rise font-serif text-xl tracking-tight text-parchment-text sm:text-2xl">
                                        TCM-Sage<span className="text-primary-dark">.</span>
                                        <span className="mt-1 block font-sans text-[0.65rem] font-normal uppercase tracking-[0.2em] text-[#6d6558] sm:text-[0.7rem]">
                                            {copy("Recorded reading", "预录阅读", "預錄閱讀")}
                                            {heroSourceLabel ? ` · ${heroSourceLabel}` : ""}
                                        </span>
                                    </h1>
                                    <p className="animate-rise-delay-1 mt-3 max-w-2xl text-sm leading-relaxed text-[#5c5548]">
                                        {copy(
                                            "A research preview: open the cited classical passage, then inspect the recorded answer and SymMap snapshot.",
                                            "研究预览：先打开引用的古籍原文，再查看整理回答与已记录的 SymMap 片段。",
                                            "研究預覽：先打開引用的古籍原文，再查看整理回答與已記錄的 SymMap 片段。",
                                        )}
                                    </p>
                                    <span className="ink-rule mt-3 sm:mt-4" aria-hidden />

                                    <div className="animate-rise-delay-2 mt-5 flex flex-wrap items-center gap-x-4 gap-y-2 sm:mt-6">
                                        <button
                                            type="button"
                                            onClick={openPassage}
                                            className="inline-flex min-h-11 items-center gap-2 bg-primary-dark px-4 py-2.5 text-sm text-parchment transition hover:brightness-110 sm:px-5"
                                        >
                                            <BookOpen size={16} />
                                            {copy("Open cited passage", "打开引用原文", "打開引用原文")}
                                        </button>
                                        <button
                                            type="button"
                                            onClick={scrollToCases}
                                            className="inline-flex min-h-11 items-center gap-1.5 px-1.5 text-sm text-[#6d6558] transition hover:text-parchment-text sm:px-2"
                                        >
                                            {copy("Six cases", "六则示例", "六則示例")}
                                            <ArrowDown size={14} />
                                        </button>
                                    </div>

                                    {parsedPassage.heading && (
                                        <p className="animate-rise-delay-2 mt-5 font-sans text-xs text-[#6d6558] sm:mt-6 sm:text-sm">
                                            {parsedPassage.heading}
                                        </p>
                                    )}

                                    <blockquote
                                        id="reading-hero"
                                        className="hero-passage animate-rise-delay-3 mt-3 max-w-3xl whitespace-pre-line font-serif text-[1.35rem] leading-[1.65] text-parchment-text text-pretty sm:mt-4 sm:text-3xl sm:leading-[1.65] lg:text-[2.15rem]"
                                    >
                                        {parsedPassage.body}
                                    </blockquote>

                                    <p className="animate-rise-delay-3 mt-4 max-w-2xl font-serif text-[0.95rem] leading-relaxed text-[#4a4338] sm:mt-6 sm:text-lg">
                                        {chinese ? selected.questionZh : selected.question}
                                    </p>
                                </div>
                            </div>
                        </section>
                    ) : (
                        <section className="mb-8 max-w-3xl">
                            <p className="mb-2 text-[0.7rem] uppercase tracking-[0.2em] text-primary">
                                {live
                                    ? copy("Controlled live preview", "受控实时预览", "受控即時預覽")
                                    : copy("Classical texts · citations · context", "古籍 · 引用 · 可追溯", "古籍 · 引用 · 可追溯")}
                            </p>
                            <h1 className="font-serif text-3xl leading-tight sm:text-4xl">
                                {live
                                    ? copy("Ask a question for free.", "免费提问。", "免費提問。")
                                    : copy("An answer is a starting point. Read the source.", "从答案，回到原文。", "從答案，回到原文。")}
                            </h1>
                            <p className="mt-3 text-sm leading-relaxed text-ink-mute">
                                {live
                                    ? copy(
                                        "The live path is checked by the server. Recorded examples below still work offline.",
                                        "实时路径需要服务器验证。下方预录示例仍可离线阅读。",
                                        "即時路徑需要伺服器驗證。下方預錄示例仍可離線閱讀。",
                                    )
                                    : copy(
                                        "Explore passages, context and recorded graph relationships from classical Chinese medicine texts.",
                                        "探索中医古籍中的文字、上下文和知识图谱关系。",
                                        "探索中醫古籍中的文字、上下文與知識圖譜關係。",
                                    )}
                            </p>
                        </section>
                    )}

                    {live && (
                        <section
                            ref={liveFormRef}
                            className="mb-8 scroll-mt-24 space-y-3 border border-primary/30 bg-sidebar-dark p-4 sm:p-5"
                            aria-label={copy("Live preview access", "实时预览访问", "即時預覽存取")}
                        >
                            <h2 className="text-sm font-semibold">
                                {copy("Controlled live preview", "受控实时预览", "受控即時預覽")}
                            </h2>
                            <p className="text-xs leading-relaxed text-ink-mute">
                                {copy(
                                    "A project access code is checked by the server when you send. Do not enter names, contact details or patient identifiers. Free services may sleep, be limited or unavailable.",
                                    "需要项目访问码；发送问题时由服务器验证。请勿输入姓名、联系方式或患者身份资料。免费服务可能休眠、限流或不可用。",
                                    "需要專案存取碼；傳送問題時由伺服器驗證。請勿輸入姓名、聯絡方式或患者身分資料。免費服務可能休眠、限流或不可用。",
                                )}
                            </p>
                            <form
                                className="space-y-3"
                                onSubmit={(event) => {
                                    event.preventDefault();
                                    void askLive();
                                }}
                            >
                                <input
                                    ref={codeInputRef}
                                    value={code}
                                    onChange={(e) => setCode(e.target.value)}
                                    type="password"
                                    autoComplete="off"
                                    maxLength={256}
                                    placeholder={copy(
                                        "Project access code (not a model API key)",
                                        "项目访问码（不是模型 API Key）",
                                        "專案存取碼（不是模型 API Key）",
                                    )}
                                    aria-label={copy("Project access code", "项目访问码", "專案存取碼")}
                                    className="w-full rounded-none border border-white/15 bg-background-dark px-3 py-2.5 text-sm"
                                />
                                <textarea
                                    value={question}
                                    onChange={(e) => setQuestion(e.target.value)}
                                    maxLength={1000}
                                    rows={3}
                                    placeholder={copy(
                                        "Ask a question about the classical texts…",
                                        "输入古籍研究问题…",
                                        "輸入古籍研究問題…",
                                    )}
                                    aria-label={copy("Research question", "研究问题", "研究問題")}
                                    className="w-full resize-y rounded-none border border-white/15 bg-background-dark px-3 py-2.5 text-sm"
                                />
                                <button
                                    type="submit"
                                    disabled={busy || !code.trim() || !question.trim()}
                                    className="inline-flex min-h-11 items-center gap-2 bg-primary-dark px-4 py-2 text-sm text-white disabled:opacity-40"
                                >
                                    {copy("Send live question", "发送实时问题", "傳送即時問題")}
                                    <ArrowRight size={14} />
                                </button>
                            </form>
                        </section>
                    )}

                    {!live && (
                        <section
                            className="mb-8 border border-white/10 border-t-primary/45 bg-sidebar-dark/60 px-4 py-4 sm:mb-10 sm:px-5"
                            aria-label={copy("Evidence path", "阅读路径", "閱讀路徑")}
                        >
                            <div className="mb-3 flex items-center gap-3 border-b border-white/10 pb-2.5">
                                <p className="text-[0.65rem] uppercase tracking-[0.2em] text-ink-mute">
                                    {copy("Reading path", "阅读路径", "閱讀路徑")}
                                </p>
                                <span className="h-px flex-1 bg-white/10" aria-hidden />
                                <span className="font-serif text-[0.7rem] tracking-wider text-primary/90">
                                    {String(RECORDED_EXAMPLES.findIndex((ex) => ex.id === selected.id) + 1).padStart(2, "0")}
                                    {" / "}
                                    {String(RECORDED_EXAMPLES.length).padStart(2, "0")}
                                </span>
                            </div>
                            <ol className="flex flex-col sm:grid sm:grid-cols-3 sm:gap-4 md:gap-5">
                                <li className="flex gap-3 sm:block">
                                    <div className="flex flex-col items-center pt-1.5 sm:hidden" aria-hidden>
                                        <span className="h-2 w-2 shrink-0 bg-primary path-dot-live" />
                                        <span className="mt-1.5 w-px flex-1 bg-primary/35" />
                                    </div>
                                    <div className="min-w-0 flex-1 pb-4 sm:pb-0">
                                        <div className="flex items-center gap-2">
                                            <span className="hidden h-2 w-2 shrink-0 bg-primary path-dot-live sm:inline-block" aria-hidden />
                                            <p className="text-xs font-medium tracking-tight text-parchment md:text-[0.8125rem]">
                                                {copy("1 · Question", "1 · 问题", "1 · 問題")}
                                            </p>
                                            <span className="hidden h-px flex-1 bg-primary/35 sm:block" aria-hidden />
                                            <ArrowRight size={12} className="hidden shrink-0 text-primary/70 sm:block" aria-hidden />
                                        </div>
                                        <p className="mt-1.5 text-xs leading-relaxed text-ink-mute sm:pl-4">
                                            {copy(
                                                "Start from the recorded research question for this case.",
                                                "从本例的预录研究问题开始。",
                                                "從本例的預錄研究問題開始。",
                                            )}
                                        </p>
                                    </div>
                                </li>
                                <li className="flex gap-3 sm:block">
                                    <div className="flex flex-col items-center pt-1.5 sm:hidden" aria-hidden>
                                        <span className="h-2 w-2 shrink-0 bg-primary/75" />
                                        <span className="mt-1.5 w-px flex-1 bg-primary/25" />
                                    </div>
                                    <div className="min-w-0 flex-1 pb-4 sm:pb-0">
                                        <div className="flex items-center gap-2">
                                            <span className="hidden h-2 w-2 shrink-0 bg-primary/75 sm:inline-block" aria-hidden />
                                            <p className="text-xs font-medium tracking-tight text-parchment md:text-[0.8125rem]">
                                                {copy("2 · Classical passage", "2 · 古籍引文", "2 · 古籍引文")}
                                            </p>
                                            <span className="hidden h-px flex-1 bg-primary/25 sm:block" aria-hidden />
                                            <ArrowRight size={12} className="hidden shrink-0 text-primary/55 sm:block" aria-hidden />
                                        </div>
                                        <button
                                            type="button"
                                            onClick={openPassage}
                                            className="mt-1 inline-flex min-h-9 max-w-full items-center gap-1.5 py-1 text-left text-xs leading-snug text-primary underline decoration-primary/40 underline-offset-4 transition hover:text-parchment hover:decoration-primary sm:mt-1.5 sm:min-h-0 sm:py-0 sm:pl-4"
                                        >
                                            <BookOpen size={12} className="shrink-0" />
                                            <span className="truncate">
                                                {heroPassage?.source ?? copy("Open source", "打开原文", "打開原文")}
                                            </span>
                                        </button>
                                    </div>
                                </li>
                                <li className="flex gap-3 sm:block">
                                    <div className="flex flex-col items-center pt-1.5 sm:hidden" aria-hidden>
                                        <span className="h-2 w-2 shrink-0 bg-primary/45" />
                                    </div>
                                    <div className="min-w-0 flex-1">
                                        <div className="flex items-center gap-2">
                                            <span className="hidden h-2 w-2 shrink-0 bg-primary/45 sm:inline-block" aria-hidden />
                                            <p className="text-xs font-medium tracking-tight text-parchment md:text-[0.8125rem]">
                                                {copy("3 · SymMap evidence", "3 · SymMap 证据", "3 · SymMap 證據")}
                                            </p>
                                        </div>
                                        <div className="mt-1.5 sm:pl-4">
                                            {graphCitation ? (
                                                <p className="max-w-full truncate border-l-2 border-primary/50 bg-white/[0.03] px-2 py-0.5 text-xs text-parchment/85">
                                                    {formatGraphFact(graphCitation.fact)}
                                                </p>
                                            ) : (
                                                <p className="text-xs leading-relaxed text-ink-mute">
                                                    {copy("No graph relationship in this case", "本例无图谱关系", "本例無圖譜關係")}
                                                </p>
                                            )}
                                        </div>
                                    </div>
                                </li>
                            </ol>
                        </section>
                    )}

                    <section
                        ref={casesRef}
                        aria-label={copy("Recorded examples", "预录示例", "預錄示例")}
                        className="mb-10 scroll-mt-20"
                    >
                        <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
                            <div>
                                <h2 className="font-serif text-2xl text-parchment">
                                    {copy("Six recorded cases", "六则预录示例", "六則預錄示例")}
                                </h2>
                                <p className="mt-1 max-w-xl text-sm text-ink-mute">
                                    {copy(
                                        "Manually curated and offline. Each case links a question to a classical citation and a recorded SymMap snapshot.",
                                        "人工整理，可离线回放。每则都连回古籍引文与已记录的 SymMap 关系。",
                                        "人工整理，可離線回放。每則都連回古籍引文與已記錄的 SymMap 關係。",
                                    )}
                                </p>
                            </div>
                            <p className="text-xs uppercase tracking-[0.16em] text-ink-mute/80">
                                {copy("Prerecorded · not live generation", "预录 · 非实时生成", "預錄 · 非即時生成")}
                            </p>
                        </div>

                        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                            {RECORDED_EXAMPLES.map((example, index) => {
                                const active = selected.id === example.id && !live;
                                const caseSource = firstTextCitation(example)?.source;
                                return (
                                    <button
                                        key={example.id}
                                        type="button"
                                        aria-pressed={active}
                                        disabled={live}
                                        onClick={() => {
                                            void replay(example);
                                            setHeroScrollTick((tick) => tick + 1);
                                        }}
                                        className={`group relative min-h-[5.5rem] border px-4 py-4 text-left transition disabled:cursor-not-allowed disabled:opacity-45 ${
                                            active
                                                ? "case-active border-primary/60 bg-primary/12"
                                                : "border-white/10 bg-sidebar-dark/60 hover:border-white/25 hover:bg-study/40"
                                        }`}
                                    >
                                        {active && <span className="case-active-bar" aria-hidden />}
                                        <div className="mb-2 flex items-center justify-between gap-2">
                                            <span className={`font-serif text-sm ${active ? "text-primary" : "text-primary/80"}`}>
                                                {String(index + 1).padStart(2, "0")}
                                            </span>
                                            {active && (
                                                <span className="text-[0.65rem] uppercase tracking-[0.14em] text-primary">
                                                    {copy("Reading", "当前", "目前")}
                                                </span>
                                            )}
                                        </div>
                                        <p className="font-serif text-base leading-snug text-parchment">
                                            {chinese ? example.titleZh : example.title}
                                        </p>
                                        <p className="mt-2 line-clamp-2 text-xs leading-relaxed text-ink-mute">
                                            {chinese ? example.questionZh : example.question}
                                        </p>
                                        {caseSource && (
                                            <span className="mt-2.5 inline-block max-w-full truncate border border-white/12 bg-white/5 px-1.5 py-0.5 text-[0.65rem] leading-tight text-ink-mute">
                                                {caseSource}
                                            </span>
                                        )}
                                    </button>
                                );
                            })}
                        </div>
                    </section>

                    {!live && (
                        <section className="mb-8 flex flex-wrap items-center justify-between gap-3 border border-white/10 bg-sidebar-dark/40 px-4 py-4">
                            <p className="max-w-xl text-sm text-ink-mute">
                                {copy(
                                    "Want to ask your own question or see the original research interface? Ask a live question for free.",
                                    "想问自己的问题，或看原来的完整研究界面？可免费实时提问。",
                                    "想問自己的問題，或看原來的完整研究介面？可免費即時提問。",
                                )}
                            </p>
                            <div className="flex flex-wrap gap-2">
                                <Link
                                    href="/system"
                                    className="inline-flex min-h-11 items-center gap-2 border border-primary/45 px-4 py-2 text-sm text-parchment transition hover:bg-primary/10"
                                >
                                    {copy("Open full system", "打开完整系统", "打開完整系統")}
                                    <ArrowRight size={14} />
                                </Link>
                                <button
                                    type="button"
                                    onClick={enterLive}
                                    className="inline-flex min-h-11 items-center gap-2 border border-white/20 px-4 py-2 text-sm text-parchment transition hover:bg-primary/10"
                                >
                                    <LockKeyhole size={14} />
                                    {copy("Ask live", "实时问答", "即時問答")}
                                    <ArrowRight size={14} />
                                </button>
                            </div>
                        </section>
                    )}

                    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_300px]">
                        <section ref={answerRef} className="min-w-0 scroll-mt-24">
                            <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs text-ink-mute">
                                <span aria-live="polite">
                                    {busy
                                        ? copy("Writing…", "正在输出…", "正在輸出…")
                                        : output.recorded
                                            ? copy(
                                                "Recorded example · manually curated · inspect the source",
                                                "预录示例 · 人工整理 · 原文可核对",
                                                "預錄示例 · 人工整理 · 原文可核對",
                                            )
                                            : copy("Live output · fallible", "实时输出 · 可能出错", "即時輸出 · 可能出錯")}
                                </span>
                                {busy ? (
                                    <button type="button" onClick={stop} className="inline-flex items-center gap-1 hover:text-parchment">
                                        <Square size={12} />
                                        {copy("Stop", "停止", "停止")}
                                    </button>
                                ) : (
                                    <button
                                        type="button"
                                        onClick={() => void replay()}
                                        className="inline-flex items-center gap-1 text-primary hover:underline"
                                    >
                                        <Play size={13} />
                                        {output.recorded
                                            ? copy("Read curated answer", "阅读整理回答", "閱讀整理回答")
                                            : copy("Replay example", "回放示例", "回放示例")}
                                    </button>
                                )}
                            </div>

                            <h2 className="mb-4 font-serif text-xl leading-snug sm:text-2xl">
                                {output.recorded ? (chinese ? selected.questionZh : selected.question) : question}
                            </h2>

                            {output.content ? (
                                <MessageBubble message={output} onCitationClick={setActiveCitation} isStreaming={busy} />
                            ) : (
                                <div className="passage-plane px-6 py-6 font-serif text-sm text-parchment-text">
                                    {copy("Preparing response…", "准备输出…", "準備輸出…")}
                                </div>
                            )}

                            {error && (
                                <p role="alert" className="mb-4 border border-amber-600/30 bg-amber-900/15 p-3 text-sm text-amber-100">
                                    {error}
                                </p>
                            )}
                        </section>

                        {output.recorded && (
                            <aside className="self-start border border-white/10 bg-sidebar-dark/70 p-4">
                                <h2 className="mb-2 flex items-center gap-2 text-sm font-semibold">
                                    <Network size={16} />
                                    {copy("Recorded graph snapshot", "预录图谱片段", "預錄圖譜片段")}
                                </h2>
                                <p className="mb-3 text-xs leading-relaxed text-ink-mute">
                                    {copy(
                                        "Relationships recorded in SymMap 2.0; separate from the classical citation and not evidence of clinical benefit.",
                                        "SymMap 2.0 中记录的关系；不是临床有效性证明，也不等同于古籍引文。",
                                        "SymMap 2.0 中記錄的關係；不是臨床有效性證明，也不等同於古籍引文。",
                                    )}
                                </p>
                                {graphCitation && (
                                    <div className="h-52 overflow-hidden bg-parchment">
                                        <KGViewer citation={graphCitation} subgraph={selected.graph} />
                                    </div>
                                )}
                                <Link
                                    href={`/kg/${encodeURIComponent(selected.graphEntity)}`}
                                    className="mt-3 inline-flex items-center gap-1 text-xs text-primary hover:underline"
                                >
                                    {copy("Explore recorded relationships", "查看已记录关系", "查看已記錄關係")}
                                    <ArrowRight size={12} />
                                </Link>
                            </aside>
                        )}
                    </div>

                    <section className="mt-14 grid gap-6 border-t border-white/10 pt-8 text-sm sm:grid-cols-3">
                        <div>
                            <h2 className="mb-2 flex items-center gap-2 font-semibold">
                                <BookOpen size={15} />
                                {copy("Retrieve", "检索", "檢索")}
                            </h2>
                            <p className="text-xs leading-relaxed text-ink-mute">
                                {copy(
                                    "The live path retrieves classical passages and may add graph context. Showcase examples read local records only.",
                                    "实时路径检索古籍段落，并可结合图谱；示例路径只读取本地记录。",
                                    "即時路徑檢索古籍段落，並可結合圖譜；示例路徑只讀取本地記錄。",
                                )}
                            </p>
                        </div>
                        <div>
                            <h2 className="mb-2 font-semibold">{copy("Generate and check", "生成与检查", "生成與檢查")}</h2>
                            <p className="text-xs leading-relaxed text-ink-mute">
                                {copy(
                                    "The research pipeline classifies, generates and checks responses. Verification is fallible and cannot guarantee correctness.",
                                    "研究系统包含问题分类、生成和验证步骤。验证也会失败，不能保证正确。",
                                    "研究系統包含問題分類、生成與驗證步驟。驗證也會失敗，不能保證正確。",
                                )}
                            </p>
                        </div>
                        <div>
                            <h2 className="mb-2 font-semibold">{copy("Return to evidence", "回到证据", "回到證據")}</h2>
                            <p className="text-xs leading-relaxed text-ink-mute">
                                {copy(
                                    "Open citations to inspect the text. Historical claims in a classical source are not modern scientific evidence.",
                                    "打开引用查看原文。古籍中的历史主张不等于现代科学证据。",
                                    "打開引用查看原文。古籍中的歷史主張不等於現代科學證據。",
                                )}
                            </p>
                        </div>
                    </section>
                </div>
            </main>

            {activeCitation && (
                <div
                    className="chat-citation-overlay"
                    role="dialog"
                    aria-modal="true"
                    aria-label={copy("Cited passage", "引用原文", "引用原文")}
                    onClick={(event) => {
                        if (event.target === event.currentTarget) setActiveCitation(null);
                    }}
                >
                    <CitationPanel
                        key={`${activeCitation.type}-${activeCitation.number}`}
                        citation={activeCitation}
                        onClose={() => setActiveCitation(null)}
                        closeButtonRef={citationCloseRef}
                    />
                </div>
            )}
        </>
    );
}
