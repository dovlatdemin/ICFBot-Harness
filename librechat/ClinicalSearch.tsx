import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { ArrowLeft, ExternalLink, Search } from 'lucide-react';
import { Link, useLocation } from 'react-router-dom';
import { Button, Input, Tabs, TabsContent, TabsList, TabsTrigger } from '@librechat/client';
import { request } from 'librechat-data-provider';

type Source = 'icf' | 'pubmed';
type Category = { code: string; title: string; uri?: string };
type Article = { pmid: string; title: string | null; abstract: string };
type Results = {
  status: 'ok' | 'verified' | 'not_found' | 'invalid' | 'unavailable';
  message?: string;
  release?: string;
  code?: string;
  title?: string;
  uri?: string;
  candidates?: Category[];
  articles?: Article[];
};

function whoLink(uri?: string) {
  const match = uri?.match(
    /^https?:\/\/id\.who\.int\/icd\/release\/11\/(\d{4}-\d{2})\/icf\/(\d+(?:\/(?:other|unspecified))?)$/,
  );
  return match ? `https://icd.who.int/browse/${match[1]}/icf/ru#${match[2]}` : undefined;
}

function ResultList({ result, source }: { result: Results; source: Source }) {
  if (result.status === 'invalid' || result.status === 'unavailable') {
    return <p role="alert" className="text-text-primary">{result.message}</p>;
  }
  if (result.status === 'not_found') {
    return <p>Код {result.code} не найден в выпуске МКФ {result.release}.</p>;
  }
  if (source === 'pubmed') {
    if (!result.articles?.length) {
      return <p>По этому запросу статьи не найдены.</p>;
    }
    return (
      <ul className="divide-border-light divide-y" aria-label="Публикации PubMed">
        {result.articles.map((article) => (
          <li key={article.pmid} className="space-y-2 py-4">
            <a
              href={`https://pubmed.ncbi.nlm.nih.gov/${encodeURIComponent(article.pmid)}/`}
              target="_blank"
              rel="noreferrer"
              className="text-text-primary inline-flex items-baseline gap-2 font-semibold underline-offset-4 hover:underline"
            >
              {article.title || 'Запись PubMed'}
              <ExternalLink className="size-3.5 shrink-0" aria-hidden="true" />
            </a>
            <p className="text-text-secondary text-sm">PMID {article.pmid}</p>
            {article.abstract && (
              <details className="text-text-secondary text-sm">
                <summary className="w-fit cursor-pointer">Аннотация</summary>
                <p className="mt-2 whitespace-pre-line">{article.abstract}</p>
              </details>
            )}
          </li>
        ))}
      </ul>
    );
  }
  const categories: Category[] = result.code && result.title
    ? [{ code: result.code, title: result.title, uri: result.uri }]
    : result.candidates ?? [];
  if (!categories.length) {
    return <p>По этому запросу коды не найдены.</p>;
  }
  return (
    <>
      <p className="text-text-secondary mb-2 text-sm">Выпуск МКФ {result.release}</p>
      <ul className="divide-border-light divide-y" aria-label="Коды МКФ">
        {categories.map(({ code, title, uri }) => {
          const link = whoLink(uri);
          return (
            <li className="flex items-baseline gap-4 py-3" key={code}>
              <code className="bg-surface-secondary rounded px-2 py-1 text-sm">{code}</code>
              {link ? (
                <a href={link} target="_blank" rel="noreferrer" className="underline-offset-4 hover:underline">
                  {title}
                </a>
              ) : (
                <span>{title}</span>
              )}
            </li>
          );
        })}
      </ul>
    </>
  );
}

function SearchForm({ source }: { source: Source }) {
  const [query, setQuery] = useState('');
  const [result, setResult] = useState<Results>();
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const pending = useRef<AbortController | null>(null);
  const isIcf = source === 'icf';
  useEffect(() => () => pending.current?.abort(), []);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const text = query.trim();
    if (!text || busy) {
      return;
    }
    const controller = new AbortController();
    pending.current = controller;
    setBusy(true);
    setResult(undefined);
    setError('');
    try {
      const response = await request.authenticatedFetch('/api/icfbot/research', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source, query: text }),
        signal: controller.signal,
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error?.message ?? 'Поиск временно недоступен.');
      }
      setResult(data);
    } catch (cause) {
      if (!controller.signal.aborted) {
        setError(cause instanceof Error ? cause.message : 'Поиск временно недоступен.');
      }
    } finally {
      if (!controller.signal.aborted) {
        setBusy(false);
      }
    }
  }

  return (
    <div className="space-y-5">
      <form onSubmit={submit} className="space-y-2">
        <label htmlFor={`clinical-${source}-query`} className="block text-sm font-medium">
          {isIcf ? 'Код или термин МКФ' : 'Поисковый запрос PubMed'}
        </label>
        <div className="flex flex-wrap items-center gap-2">
          <Input
            id={`clinical-${source}-query`}
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={isIcf ? 'Например, d450 или ходьба' : 'Например, stroke gait rehabilitation'}
            className="min-w-0 grow basis-52"
            maxLength={180}
            autoComplete="off"
          />
          <Button type="submit" disabled={!query.trim() || busy} className="gap-2">
            <Search className="size-4" aria-hidden="true" />
            Найти
          </Button>
        </div>
      </form>
      <div aria-live="polite" aria-busy={busy}>
        {busy && <p className="text-text-secondary text-sm">Идёт поиск…</p>}
        {error && <p role="alert">{error}</p>}
        {result && <ResultList result={result} source={source} />}
      </div>
    </div>
  );
}

export default function ClinicalSearch() {
  const location = useLocation();
  const from = location.state?.from;
  const back = typeof from === 'string' && from.startsWith('/c/') ? from : '/c/new';
  return (
    <main className="text-text-primary h-full overflow-y-auto">
      <div className="mx-auto w-full max-w-3xl px-5 py-7 sm:px-10 sm:py-10">
        <Link to={back} className="text-text-secondary mb-6 inline-flex items-center gap-2 text-sm hover:underline">
          <ArrowLeft className="size-4" aria-hidden="true" />
          К чату
        </Link>
        <h1 className="mb-6 text-3xl font-semibold">Поиск</h1>
        <Tabs defaultValue="icf">
          <TabsList aria-label="Справочники" className="bg-surface-secondary gap-1 p-1">
            <TabsTrigger value="icf">МКФ</TabsTrigger>
            <TabsTrigger value="pubmed">PubMed</TabsTrigger>
          </TabsList>
          <TabsContent value="icf" forceMount className="mt-5 p-0 data-[state=inactive]:hidden">
            <SearchForm source="icf" />
          </TabsContent>
          <TabsContent value="pubmed" forceMount className="mt-5 p-0 data-[state=inactive]:hidden">
            <SearchForm source="pubmed" />
          </TabsContent>
        </Tabs>
      </div>
    </main>
  );
}
