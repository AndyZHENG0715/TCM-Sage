"use client";

import { useState, useRef, useEffect } from "react";
import { ArrowUp } from "lucide-react";
import { useI18n } from "@/i18n/context";
import { ARENA_SAMPLE_PROMPTS } from "@/lib/arenaPrompts";

interface ChatInputProps {
    onSend: (message: string) => void;
    isLoading: boolean;
}

const STARTERS = {
    en: [
        { label: "Hirudo nature & use", query: "What is the nature and flavor of hirudo (水蛭)? Which classic records it, and what does it treat?" },
        { label: "Cnidium incompatibilities", query: "What incompatibilities does cnidium seed (蛇床子) have? What herbs does it clash with?" },
        { label: "Mahuang Tang formula", query: "What is the full composition and dosage of Mahuang Tang? Please cite the original text." },
        { label: "Duhuo Jisheng Tang", query: "How many herbs are in Duhuo Jisheng Tang? List them all with dosages." },
        { label: "Aconite in Shennong", query: "What does the Shennong Bencao Jing say about the nature and flavor of aconite (附子)?" },
    ],
    zh: ARENA_SAMPLE_PROMPTS.slice(0, 5).map((item) => ({
        label: item.label,
        query: item.query,
    })),
    "zh-Hant": [
        { label: "水蛭性味功效", query: "水蛭的性味是什麼？出自哪本經典？主治什麼？" },
        { label: "蛇床子配伍禁忌", query: "蛇床子有哪些配伍禁忌？惡什麼藥？" },
        { label: "麻黃湯組成劑量", query: "麻黃湯的完整藥物組成和劑量是什麼？請引用原文。" },
        { label: "獨活寄生湯全方", query: "獨活寄生湯有多少味藥？請全部列出並註明劑量。" },
        { label: "附子性味原文", query: "附子的性味，神農本草經原文怎麼說？" },
    ],
} as const;

export function ChatInput({ onSend, isLoading }: ChatInputProps) {
    const [input, setInput] = useState("");
    const textareaRef = useRef<HTMLTextAreaElement>(null);
    const { t, locale } = useI18n();
    const prompts = STARTERS[locale];

    const handleSubmit = () => {
        if (!input.trim() || isLoading) return;
        onSend(input);
        setInput("");
    };

    const handleKeyDown = (e: React.KeyboardEvent) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleSubmit();
        }
    };

    useEffect(() => {
        if (textareaRef.current) {
            textareaRef.current.style.height = "auto";
            textareaRef.current.style.height = `${Math.min(
                textareaRef.current.scrollHeight,
                200
            )}px`;
        }
    }, [input]);

    const canSend = Boolean(input.trim()) && !isLoading;

    return (
        <div className="chat-composer-shell">
            <p className="mb-2 text-center text-[0.65rem] font-sans uppercase tracking-[0.18em] text-ink-mute">
                {t.chat.starterLabel}
            </p>

            <div className="chat-prompt-rail">
                {prompts.map((item) => (
                    <button
                        key={item.label}
                        type="button"
                        onClick={() => onSend(item.query)}
                        disabled={isLoading}
                        className="chat-prompt-chip"
                    >
                        {item.label}
                    </button>
                ))}
            </div>

            <div className="chat-composer">
                <label className="sr-only" htmlFor="chat-composer-input">
                    {t.chat.inputPlaceholder}
                </label>
                <textarea
                    id="chat-composer-input"
                    ref={textareaRef}
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={handleKeyDown}
                    placeholder={t.chat.inputPlaceholder}
                    rows={1}
                    disabled={isLoading}
                    className="font-sans"
                />

                <div className="chat-composer-actions">
                    <button
                        type="button"
                        onClick={handleSubmit}
                        disabled={!canSend}
                        data-ready={canSend ? "true" : "false"}
                        className="chat-send"
                        aria-label={t.arena.submit}
                    >
                        <ArrowUp size={20} />
                    </button>
                </div>
            </div>

            <p className="mt-2 text-center text-[0.7rem] text-ink-mute/80">
                {t.chat.composerHint}
            </p>
            <p className="mt-1 text-center text-xs text-ink-mute/70">{t.chat.disclaimer}</p>
        </div>
    );
}
