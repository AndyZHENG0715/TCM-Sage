"use client";

import { ChunkContext, fetchChunkContext } from "@/lib/api";
import { getDisplaySourceLabel, getOcrArtifacts } from "@/lib/citations";
import { useI18n } from "@/i18n/context";
import { Citation, GraphCitation, TextCitation } from "@/lib/types";
import { BookOpen, ExternalLink, Loader2, Network, X } from "lucide-react";
import Link from "next/link";
import { useEffect, useState, type RefObject } from "react";
import { KGViewer } from "./KGViewer";
import { recordedGraph } from "@/lib/showcase";

interface CitationPanelProps {
    citation: Citation | null;
    onClose: () => void;
    closeButtonRef?: RefObject<HTMLButtonElement | null>;
}

function HighlightedText({
    text,
    start,
    end,
}: {
    text: string;
    start: number;
    end: number;
}) {
    const safeStart = Math.max(0, start);
    const safeEnd = Math.max(safeStart, end);
    const before = text.slice(0, safeStart);
    const highlighted = text.slice(safeStart, safeEnd);
    const after = text.slice(safeEnd);

    if (!highlighted) {
        return <>{text}</>;
    }

    return (
        <>
            {before}
            <mark className="bg-primary/20 px-0.5 text-parchment-text">
                {highlighted}
            </mark>
            {after}
        </>
    );
}

function TextCitationContent({
    citation,
    onSourceLabelResolved
}: {
    citation: TextCitation;
    onSourceLabelResolved?: (label: string) => void;
}) {
    const { t } = useI18n();
    const chunkId = citation.chunk_id;
    const [context, setContext] = useState<ChunkContext | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [showFullText, setShowFullText] = useState(false);

    useEffect(() => {
        if (!chunkId || !showFullText || context) {
            return;
        }

        let isCancelled = false;

        fetchChunkContext(chunkId)
            .then((data) => {
                if (!isCancelled) {
                    setContext(data);
                }
            })
            .catch((fetchError) => {
                if (!isCancelled) {
                    setError(
                        fetchError instanceof Error
                            ? fetchError.message
                            : t.citation.loadingContext
                    );
                }
            });

        return () => {
            isCancelled = true;
        };
    }, [chunkId, context, showFullText, t.citation.loadingContext]);

    useEffect(() => {
        const label = getDisplaySourceLabel(
            citation.source,
            context?.chapter_display || context?.chapter
        );
        const display = [context?.book, label].filter(Boolean).join(" — ");
        if (display) {
            onSourceLabelResolved?.(display);
        } else {
            onSourceLabelResolved?.(label || t.citation.textSource);
        }
    }, [citation.source, context, onSourceLabelResolved, t.citation.textSource]);

    const loading = showFullText && !context && !error;

    // Determine what text to show based on toggle state
    const paragraphText = showFullText && context?.paragraph_text
        ? context.paragraph_text
        : citation.content;

    // Highlights only apply when we have the full context mapping
    const paragraphStart = showFullText ? (context?.paragraph_highlight_start ?? 0) : 0;
    const paragraphEnd = showFullText
        ? (context?.paragraph_highlight_end ?? paragraphText.length)
        : paragraphText.length;

    const ocrArtifacts = getOcrArtifacts(paragraphText);

    return (
        <div className="space-y-6">
            <div className="space-y-3">
                <div className="flex items-center justify-between gap-3">
                    <h3 className="font-sans text-[0.7rem] font-semibold uppercase tracking-[0.16em] text-[#8c8578]">
                        {t.citation.passageContent}
                    </h3>
                    {chunkId && (
                        <button
                            type="button"
                            onClick={() => setShowFullText(!showFullText)}
                            className="text-xs font-semibold text-primary-dark hover:underline"
                        >
                            {showFullText ? t.citation.viewSnippet : t.citation.viewFullParagraph}
                        </button>
                    )}
                </div>
                <div className="citation-passage">
                    <p className="whitespace-pre-wrap font-serif text-lg leading-loose text-parchment-text">
                        {loading ? (
                            <span className="inline-flex items-center gap-2 text-[#8c8578]">
                                <Loader2 size={16} className="animate-spin" />
                                {t.citation.loadingContext}
                            </span>
                        ) : (
                            <HighlightedText
                                text={paragraphText}
                                start={paragraphStart}
                                end={paragraphEnd}
                            />
                        )}
                    </p>
                </div>
            </div>

            {ocrArtifacts.length > 0 && (
                <div className="border border-amber-700/25 bg-amber-50/80 px-4 py-3 text-sm text-amber-950">
                    {t.citation.ocrWarning} {ocrArtifacts.join(", ")}
                </div>
            )}

            {error && (
                <div className="border border-red-300/80 bg-red-50 px-4 py-3 text-sm text-red-800">
                    {error}
                </div>
            )}

            <p className="border border-[#dcd3b8] bg-[#f7f2e6] px-3 py-2 text-xs leading-relaxed text-[#5c5548]">
                {citation.recorded
                    ? t.citation.recordedScore
                    : `${t.citation.relevance}: ${citation.score.toFixed(3)} · ${t.citation.scoreDisclaimer}`}
            </p>
        </div>
    );
}

function GraphCitationContent({ citation }: { citation: GraphCitation }) {
    const { t } = useI18n();
    const seed = citation.fact.match(/^(.+?)\s*--/)?.[1]?.trim() ?? "";
    return (
        <div className="space-y-6">
            <div className="space-y-2">
                <h3 className="font-sans text-[0.7rem] font-semibold uppercase tracking-[0.16em] text-[#8c8578]">
                    {t.citation.factRelationship}
                </h3>
                <KGViewer citation={citation} subgraph={recordedGraph(seed)} />
            </div>

            <div className="space-y-3">
                <h3 className="font-sans text-[0.7rem] font-semibold uppercase tracking-[0.16em] text-[#8c8578]">
                    {t.citation.traversalMetadata}
                </h3>
                <div className="grid grid-cols-2 gap-3">
                    <div className="border border-[#dcd3b8] bg-[#f7f2e6] p-3">
                        <p className="text-[0.65rem] uppercase tracking-[0.12em] text-[#8c8578]">{t.citation.depth}</p>
                        <p className="mt-1 font-serif text-lg text-parchment-text">{citation.depth}-{t.citation.hop}</p>
                    </div>
                </div>
            </div>

            {citation.source_ref && (
                <div className="space-y-3">
                    <h3 className="font-sans text-[0.7rem] font-semibold uppercase tracking-[0.16em] text-[#8c8578]">
                        {t.citation.provenance}
                    </h3>
                    <pre className="overflow-x-auto border border-[#dcd3b8] bg-[#f7f2e6] p-3 text-xs text-[#5c5548]">
                        {JSON.stringify(citation.source_ref, null, 2)}
                    </pre>
                </div>
            )}
        </div>
    );
}

export function CitationPanel({ citation, onClose, closeButtonRef }: CitationPanelProps) {
    const { t } = useI18n();
    const [sourceLabel, setSourceLabel] = useState<string>("");

    if (!citation) {
        return null;
    }

    const isText = citation.type === "text";
    const chunkId = isText ? (citation as TextCitation).chunk_id : undefined;

    return (
        <div className="citation-drawer h-full w-full shrink-0">
            <div className="citation-drawer-head">
                <div className="flex min-w-0 items-start gap-3">
                    <div className="mt-0.5 border border-primary/30 bg-primary/10 p-2 text-primary-dark">
                        <BookOpen size={18} />
                    </div>
                    <div className="min-w-0 flex-1">
                        <h2 className="font-sans text-[0.65rem] font-semibold uppercase tracking-[0.16em] text-[#8c8578]">
                            {isText ? t.citation.textSource : t.citation.graphFact}
                        </h2>
                        <p className="mt-1 truncate font-serif text-lg leading-tight text-parchment-text">
                            {sourceLabel || `Ref [${citation.number}]`}
                        </p>
                        {sourceLabel && (
                            <p className="mt-0.5 font-sans text-[0.65rem] uppercase tracking-[0.12em] text-[#8c8578]">
                                Ref [{citation.number}]
                            </p>
                        )}
                    </div>
                </div>
                <button
                    ref={closeButtonRef}
                    type="button"
                    onClick={onClose}
                    className="inline-flex min-h-11 min-w-11 shrink-0 items-center justify-center border border-transparent text-[#8c8578] transition-colors hover:border-[#dcd3b8] hover:bg-[#dcd3b8]/40 hover:text-primary-dark"
                    aria-label={t.common.close}
                >
                    <X size={18} />
                </button>
            </div>

            <div className="flex-1 overflow-y-auto p-5 sm:p-6">
                {isText ? (
                    <TextCitationContent
                        key={chunkId || `text-${citation.number}`}
                        citation={citation as TextCitation}
                        onSourceLabelResolved={setSourceLabel}
                    />
                ) : (
                    <GraphCitationContent citation={citation as GraphCitation} />
                )}
            </div>

            <div className="border-t border-[#dcd3b8] bg-[#ebe5d5] p-5 sm:p-6">
                {isText && chunkId ? (
                    <Link
                        href={`/source/${chunkId}?from=chat`}
                        target="_blank"
                        className="flex w-full items-center justify-center gap-2 bg-primary-dark px-4 py-3 font-sans text-sm font-semibold text-parchment transition hover:brightness-110"
                    >
                        <ExternalLink size={16} />
                        {t.citation.viewFullContext}
                    </Link>
                ) : (
                    <Link
                        href={`/kg/${encodeURIComponent(citation.type === "graph" ? ((citation as GraphCitation).fact.match(/^(.+?)\s*--/)?.[1]?.trim() || "graph") : "graph")}`}
                        className="flex w-full items-center justify-center gap-2 bg-primary-dark px-4 py-3 font-sans text-sm font-semibold text-parchment transition hover:brightness-110"
                    >
                        <Network size={16} />
                        {t.citation.exploreFullGraph}
                    </Link>
                )}
            </div>
        </div>
    );
}
