"use client";

import { useEffect, useMemo, useState } from "react";
import { Sidebar } from "@/components/Sidebar";
import { ChatArea } from "@/components/ChatArea";
import { CitationPanel } from "@/components/CitationPanel";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { SettingsModal } from "@/components/SettingsModal";
import { useI18n } from "@/i18n/context";
import { useChat } from "@/hooks/useChat";
import { useHistory } from "@/hooks/useHistory";
import { useKeepAlive } from "@/hooks/useKeepAlive";
import { useSettings } from "@/hooks/useSettings";
import { ChatSession, Citation, Message } from "@/lib/types";
import Link from "next/link";
import { getLiveAccessCode, PRESENTATION_MODE, setLiveAccessCode } from "@/lib/showcase";

function getCitationPanelKey(citation: Citation | null) {
    if (!citation) {
        return "empty";
    }

    if (citation.type === "text") {
        return citation.chunk_id || `text-${citation.number}`;
    }

    return `graph-${citation.number}-${citation.fact}`;
}

function buildSessionTitle(messages: Message[], defaultTitle: string, existingTitle?: string) {
    if (existingTitle && existingTitle !== defaultTitle && existingTitle !== "New Research Chat") {
        return existingTitle;
    }

    const firstUserMessage = messages.find((message) => message.role === "user");
    if (!firstUserMessage) {
        return existingTitle ?? defaultTitle;
    }

    const trimmed = firstUserMessage.content.trim();
    if (!trimmed) {
        return existingTitle ?? defaultTitle;
    }

    return `${trimmed.slice(0, 30)}${trimmed.length > 30 ? "..." : ""}`;
}

function areSessionsEquivalent(current: ChatSession | null, draft: ChatSession) {
    if (!current) {
        return false;
    }

    return (
        current.id === draft.id &&
        current.title === draft.title &&
        current.createdAt === draft.createdAt &&
        JSON.stringify(current.messages) === JSON.stringify(draft.messages)
    );
}

// The original FYP research interface. Guests may ask without a code via
// openrouter/free; an optional project code selects the fixed Nemotron free
// path. The code bar stays visible unless presentation mode is enabled.
export function FullSystem() {
    const { t, locale } = useI18n();
    const chinese = locale !== "en";
    const [accessCode, setAccessCode] = useState(getLiveAccessCode);
    const {
        defaultSettings,
        settings,
        capabilities,
        updateSettings,
        resetDefaults,
        isLoaded: isSettingsLoaded,
    } = useSettings();
    const {
        sessions,
        saveSession,
        deleteSession,
        createSession,
        isLoaded: isHistoryLoaded,
    } = useHistory();
    const {
        messages,
        isStreaming,
        sendMessage,
        setMessages,
        activeCitation,
        setActiveCitation,
        error: chatError,
    } = useChat(settings, chinese);

    useKeepAlive();

    const [currentSessionId, setCurrentSessionId] = useState<string | null>(() => createSession().id);
    const [isSettingsOpen, setIsSettingsOpen] = useState(false);
    const currentSession = useMemo(
        () => sessions.find((session) => session.id === currentSessionId) ?? null,
        [currentSessionId, sessions]
    );

    useEffect(() => {
        if (!currentSessionId || messages.length === 0) {
            return;
        }

        const draftSession: ChatSession = {
            id: currentSessionId,
            title: buildSessionTitle(messages, t.sidebar.newChat, currentSession?.title),
            messages,
            createdAt: currentSession?.createdAt ?? Date.now(),
            updatedAt: Date.now(),
        };

        if (areSessionsEquivalent(currentSession, draftSession)) {
            return;
        }

        saveSession(draftSession);
    }, [currentSession, currentSessionId, messages, saveSession, t.sidebar.newChat]);

    const handleNewChat = () => {
        const newSession = createSession();
        setCurrentSessionId(newSession.id);
        setMessages([]);
        setActiveCitation(null);
    };

    const handleDeleteSession = (sessionId: string) => {
        if (currentSessionId === sessionId) {
            const replacementSession = createSession();
            setCurrentSessionId(replacementSession.id);
            setMessages([]);
            setActiveCitation(null);
        }

        deleteSession(sessionId);
    };

    const handleSelectSession = (session: ChatSession) => {
        setCurrentSessionId(session.id);
        setMessages(session.messages);
        setActiveCitation(null);
    };

    const currentTitle = useMemo(
        () => currentSession?.title ?? buildSessionTitle(messages, t.chat.newInvestigation),
        [currentSession, messages, t.chat.newInvestigation]
    );

    if (!isSettingsLoaded || !isHistoryLoaded) {
        return (
            <div className="flex items-center justify-center h-screen bg-background-dark text-parchment">
                <div className="animate-pulse flex flex-col items-center">
                    <div className="mb-4 flex h-12 w-12 items-center justify-center border border-primary/35 bg-study font-serif text-lg text-primary">
                        經
                    </div>
                    {t.common.loading}
                </div>
            </div>
        );
    }

    return (
        <div className="flex flex-col h-screen overflow-hidden bg-background-dark text-parchment font-sans">
            {!PRESENTATION_MODE && (
                <div className="shrink-0 flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-white/10 bg-sidebar-dark px-4 py-2 text-xs text-parchment/70">
                    <Link href="/" className="text-primary hover:underline">← {chinese ? "回到示例" : "Back to the showcase"}</Link>
                    <span>{chinese ? "完整研究系统（FYP 原界面）。可直接免费提问，项目访问码选填。" : "Full research system (original FYP interface). Ask for free. Project access code optional."}</span>
                    <input
                        value={accessCode}
                        onChange={(event) => { setAccessCode(event.target.value); setLiveAccessCode(event.target.value); }}
                        type="password"
                        autoComplete="off"
                        maxLength={256}
                        placeholder={chinese ? "项目访问码" : "Project access code"}
                        aria-label="Project access code"
                        className="w-48 rounded-none border border-white/15 bg-background-dark px-2 py-1 text-parchment"
                    />
                </div>
            )}
        <div className="flex flex-1 min-h-0 overflow-hidden selection:bg-primary/30">
            <Sidebar
                sessions={sessions}
                currentSessionId={currentSessionId}
                onSelectSession={handleSelectSession}
                onNewChat={handleNewChat}
                onDeleteSession={handleDeleteSession}
                onOpenSettings={() => setIsSettingsOpen(true)}
                className="shrink-0 z-20"
            />

            <main className="flex-1 relative flex flex-col min-w-0 transition-all duration-300">
                <ErrorBoundary>
                    <ChatArea
                        messages={messages}
                        isStreaming={isStreaming}
                        title={currentTitle}
                        onSend={sendMessage}
                        onCitationClick={setActiveCitation}
                        error={chatError}
                    />
                </ErrorBoundary>
            </main>

            {activeCitation ? (
                <div className="contents lg:relative lg:block lg:h-full lg:w-[28rem] lg:shrink-0">
                    <div
                        className="fixed inset-0 z-40 bg-black/45 lg:hidden"
                        onClick={() => setActiveCitation(null)}
                        aria-hidden
                    />
                    <div className="chat-citation-dock fixed inset-y-0 right-0 z-50 w-full max-w-md shadow-2xl lg:static lg:h-full lg:max-w-none lg:shadow-none">
                        <CitationPanel
                            key={getCitationPanelKey(activeCitation)}
                            citation={activeCitation}
                            onClose={() => setActiveCitation(null)}
                        />
                    </div>
                </div>
            ) : null}

            {isSettingsOpen && (
                <SettingsModal
                    isOpen={isSettingsOpen}
                    onClose={() => setIsSettingsOpen(false)}
                    settings={settings}
                    defaultSettings={defaultSettings}
                    capabilities={capabilities}
                    onSave={updateSettings}
                    onReset={resetDefaults}
                />
            )}
        </div>
        </div>
    );
}
