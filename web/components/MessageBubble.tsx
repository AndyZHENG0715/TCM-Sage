"use client";

import { getDisplaySourceLabel } from "@/lib/citations";
import { useI18n } from "@/i18n/context";
import {
    createMarkdownComponents,
    postProcessAssistantContent,
} from "@/lib/markdown";
import { Citation, Message } from "@/lib/types";
import { cn } from "@/lib/utils";
import { AlertTriangle, Check, CheckCircle2, Copy, Info, ThumbsUp } from "lucide-react";
import { useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

interface MessageBubbleProps {
    message: Message;
    onCitationClick?: (citation: Citation) => void;
    isStreaming?: boolean;
}

export function MessageBubble({
    message,
    onCitationClick,
    isStreaming = false,
}: MessageBubbleProps) {
    const isUser = message.role === "user";
    const [copied, setCopied] = useState(false);
    const { t } = useI18n();

    const handleCopy = () => {
        navigator.clipboard.writeText(message.content);
        setCopied(true);
        setTimeout(() => setCopied(false), 2000);
    };

    const processedContent = useMemo(() => {
        if (isUser) {
            return message.content;
        }

        return postProcessAssistantContent(message.content);
    }, [isUser, message.content]);

    const markdownComponents = useMemo(
        () => createMarkdownComponents(message.citations, onCitationClick),
        [message.citations, onCitationClick]
    );

    if (isUser) {
        return (
            <div className="chat-turn chat-turn-user">
                <div className="chat-user-slab">
                    <p className="whitespace-pre-wrap font-sans text-[0.95rem] leading-relaxed text-parchment">
                        {message.content}
                    </p>
                </div>
            </div>
        );
    }

    return (
        <div className={cn("chat-turn", message.recorded && "w-full")}>
            <article className="chat-assistant-sheet">
                <div className="passage-plane">
                    {(message.severity === "informational" ||
                        message.severity === "prescriptive") && (
                        <div className="mb-3 flex flex-wrap gap-2">
                            {message.severity === "informational" && (
                                <span className="chat-severity text-blue-900/80 bg-blue-100/55">
                                    <Info size={12} /> {t.verification.informational}
                                </span>
                            )}
                            {message.severity === "prescriptive" && (
                                <span className="chat-severity text-amber-900/85 bg-amber-100/60">
                                    <AlertTriangle size={12} /> {t.verification.clinicalContext}
                                </span>
                            )}
                        </div>
                    )}

                    <div className="font-serif text-parchment-text text-lg prose-parchment">
                        <ReactMarkdown
                            remarkPlugins={[remarkGfm]}
                            components={markdownComponents}
                        >
                            {processedContent}
                        </ReactMarkdown>
                        {isStreaming && message.content.length > 0 ? (
                            <span className="chat-stream-caret" aria-hidden />
                        ) : null}
                    </div>

                    {message.verification && (
                        <div
                            className={cn(
                                "mt-3 inline-flex items-center gap-1.5 rounded-sm px-2.5 py-1 text-xs font-medium",
                                message.verification.status === "SUPPORTED"
                                    ? "bg-emerald-700/10 text-emerald-800"
                                    : "bg-amber-700/10 text-amber-900"
                            )}
                        >
                            {message.verification.status === "SUPPORTED" ? (
                                <CheckCircle2 size={12} />
                            ) : (
                                <AlertTriangle size={12} />
                            )}
                            {message.verification.status === "UNAVAILABLE"
                                ? t.verification.unavailable
                                : message.verification.status === "SUPPORTED"
                                  ? t.verification.supported
                                  : t.verification.unsupported}
                        </div>
                    )}

                    {message.citations && message.citations.length > 0 && (
                        <div className="chat-sources">
                            <p className="mb-2.5 text-[0.65rem] font-sans font-semibold uppercase tracking-[0.16em] text-[#8c8578]">
                                {t.citation.sources}
                            </p>
                            <div className="flex flex-wrap gap-2">
                                {message.citations.map((citation) => (
                                    <button
                                        key={citation.number}
                                        type="button"
                                        onClick={() => onCitationClick?.(citation)}
                                        className="chat-source-chip"
                                    >
                                        <span className="chat-source-num">{citation.number}</span>
                                        <span className="truncate max-w-[11rem] text-xs">
                                            {citation.type === "text"
                                                ? getDisplaySourceLabel(citation.source) ||
                                                  t.citation.textSource
                                                : citation.fact}
                                        </span>
                                    </button>
                                ))}
                            </div>
                        </div>
                    )}
                </div>
            </article>

            {message.content && !isStreaming && (
                <div className="mt-2 ml-1 flex items-center gap-1">
                    <button
                        type="button"
                        onClick={handleCopy}
                        className="rounded-sm p-2 text-ink-mute transition-colors hover:bg-primary/10 hover:text-primary"
                        title={copied ? t.common.copied : t.chat.copyResponse}
                        aria-label={copied ? t.common.copied : t.chat.copyResponse}
                    >
                        {copied ? <Check size={16} /> : <Copy size={16} />}
                    </button>
                    {!message.recorded && (
                        <button
                            type="button"
                            className="rounded-sm p-2 text-ink-mute transition-colors hover:bg-primary/10 hover:text-primary"
                            title={t.chat.helpful}
                            aria-label={t.chat.helpful}
                        >
                            <ThumbsUp size={16} />
                        </button>
                    )}
                </div>
            )}
        </div>
    );
}
