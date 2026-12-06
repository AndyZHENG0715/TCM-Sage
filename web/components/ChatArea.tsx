"use client";

import { Message, Citation } from "@/lib/types";
import { useI18n } from "@/i18n/context";
import { MessageBubble } from "./MessageBubble";
import { ChatInput } from "./ChatInput";
import { useEffect, useRef, useState, useCallback } from "react";
import { AlertTriangle, ArrowDown } from "lucide-react";

interface ChatAreaProps {
    messages: Message[];
    isStreaming: boolean;
    title: string | null;
    onSend: (message: string) => void;
    onCitationClick: (citation: Citation) => void;
    error?: string | null;
}

export function ChatArea({
    messages,
    isStreaming,
    title,
    onSend,
    onCitationClick,
    error = null,
}: ChatAreaProps) {
    const scrollRef = useRef<HTMLDivElement>(null);
    const [isUserScrolledUp, setIsUserScrolledUp] = useState(false);
    const { t } = useI18n();

    const visibleMessages = messages.filter(
        (m) => m.role === "user" || m.content.length > 0
    );
    const hasConversation = visibleMessages.length > 0;
    const lastAssistant = [...messages].reverse().find((m) => m.role === "assistant");
    const showWaitingStatus =
        isStreaming && (!lastAssistant || lastAssistant.content.length === 0);

    const isNearBottom = useCallback(() => {
        const el = scrollRef.current;
        if (!el) return true;
        return el.scrollHeight - el.scrollTop - el.clientHeight < 100;
    }, []);

    useEffect(() => {
        if (scrollRef.current && !isUserScrolledUp) {
            scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
        }
    }, [messages, isStreaming, isUserScrolledUp, error]);

    const handleSend = useCallback(
        (message: string) => {
            setIsUserScrolledUp(false);
            onSend(message);
        },
        [onSend]
    );

    const handleScroll = useCallback(() => {
        setIsUserScrolledUp(!isNearBottom());
    }, [isNearBottom]);

    const scrollToBottom = useCallback(() => {
        setIsUserScrolledUp(false);
        if (scrollRef.current) {
            scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
        }
    }, []);

    return (
        <div className="chat-room flex flex-col h-full relative">
            <header className="chat-header sticky top-0 z-10 px-5 py-3.5 sm:px-6">
                <p className="text-center text-[0.65rem] font-sans uppercase tracking-[0.22em] text-ink-mute">
                    {t.chat.emptyEyebrow}
                </p>
                <h2 className="mt-1 text-center font-serif text-lg font-medium text-parchment truncate">
                    {title || t.chat.newInvestigation}
                </h2>
                <span className="chat-header-mark mt-2.5 block" aria-hidden />
            </header>

            <div
                ref={scrollRef}
                onScroll={handleScroll}
                className="flex-1 overflow-y-auto w-full px-4 sm:px-6 py-5 scroll-smooth motion-reduce:scroll-auto"
            >
                {!hasConversation ? (
                    <div className="chat-empty select-none">
                        <div className="chat-empty-seal" aria-hidden>
                            經
                        </div>
                        <p className="mb-2 text-[0.7rem] font-sans uppercase tracking-[0.2em] text-ink-mute">
                            {t.chat.emptyEyebrow}
                        </p>
                        <h3 className="mb-3 font-serif text-2xl font-semibold text-parchment text-balance">
                            {t.chat.welcomeTitle}
                        </h3>
                        <span className="ink-rule mx-auto mb-4" aria-hidden />
                        <p className="text-sm leading-relaxed text-ink-mute text-pretty">
                            {t.chat.welcomeDescription}
                        </p>
                    </div>
                ) : (
                    <div className="chat-thread">
                        {visibleMessages.map((msg, idx) => (
                            <MessageBubble
                                key={`${msg.role}-${msg.timestamp ?? idx}-${idx}`}
                                message={msg}
                                onCitationClick={onCitationClick}
                                isStreaming={
                                    isStreaming &&
                                    idx === visibleMessages.length - 1 &&
                                    msg.role === "assistant"
                                }
                            />
                        ))}

                        {showWaitingStatus && (
                            <div className="chat-stream-status" role="status" aria-live="polite">
                                <span className="chat-stream-dot" aria-hidden />
                                {t.chat.streaming}
                            </div>
                        )}
                    </div>
                )}
            </div>

            {isUserScrolledUp && (
                <button
                    type="button"
                    onClick={scrollToBottom}
                    className="chat-scroll-fab"
                    aria-label={t.common.scrollToBottom}
                >
                    <ArrowDown size={18} />
                </button>
            )}

            <div className="w-full bg-gradient-to-t from-background-dark via-background-dark/95 to-transparent pt-3">
                {error ? (
                    <div className="chat-error" role="alert">
                        <AlertTriangle size={18} className="mt-0.5 shrink-0 text-[#e8a48a]" />
                        <div className="min-w-0">
                            <p className="text-pretty">{error}</p>
                            <p className="mt-1 text-xs text-[#e8a48a]/80">{t.chat.errorRetryHint}</p>
                        </div>
                    </div>
                ) : null}
                <ChatInput
                    onSend={handleSend}
                    isLoading={isStreaming}
                />
            </div>
        </div>
    );
}
