import { useCallback, useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { Button } from '@librechat/client';
import { request } from 'librechat-data-provider';

type Transport = 'stdio' | 'sse';
type Scale = 'mrs' | 'rmi' | 'shrm';
type Answers = Record<string, boolean>;
type Catalogue = {
  mrs: {
    title: string;
    source: string;
    questions: Record<string, string>;
    branches: Record<string, [string | number, string | number]>;
  };
  rmi: { title: string; source: string; items: string[] };
  shrm: { title: string; source: string; grades: string[] };
};
type Calculation = {
  status: 'ok' | 'incomplete';
  score?: number;
  maximum?: number;
  description?: string;
  questions?: string[];
};
type Packet = { direction: 'request' | 'response'; message: object };
type Exchange<T> = {
  status: 'ok' | 'unavailable' | 'invalid';
  data?: T;
  message?: string;
  trace?: Packet[];
};

const selectClass =
  'border-border-medium bg-surface-primary text-text-primary focus-visible:ring-ring w-full rounded-md border p-2 text-sm focus-visible:outline-none focus-visible:ring-2';

async function callTool<T>(
  transport: Transport,
  tool: string,
  args: object,
  signal: AbortSignal,
): Promise<Exchange<T>> {
  const response = await request.authenticatedFetch('/api/icfbot/rehab', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ transport, tool, arguments: args }),
    signal,
  });
  const body = await response.json();
  if (!response.ok) {
    throw new Error(body.error?.message ?? 'MCP-вызов не удался.');
  }
  return body;
}

function BooleanField({
  label,
  value,
  onChange,
}: {
  label: string;
  value: boolean | undefined;
  onChange: (value: boolean | undefined) => void;
}) {
  return (
    <label className="block space-y-1 text-sm">
      <span>{label}</span>
      <select
        className={selectClass}
        value={value === undefined ? '' : String(value)}
        onChange={(event) =>
          onChange(event.target.value === '' ? undefined : event.target.value === 'true')
        }
      >
        <option value="">Выберите ответ</option>
        <option value="true">Да</option>
        <option value="false">Нет</option>
      </select>
    </label>
  );
}

function Inspector({ trace }: { trace: Packet[] }) {
  if (trace.length === 0) {
    return null;
  }
  return (
    <details className="border-border-light border-t pt-3 text-sm">
      <summary className="cursor-pointer font-medium">Обмен JSON-RPC</summary>
      <ol className="mt-2 space-y-2">
        {trace.map(({ direction, message }, index) => (
          <li key={index}>
            <p className="text-text-secondary text-xs">
              {direction === 'request' ? 'Клиент → сервер' : 'Сервер → клиент'}
            </p>
            <pre className="bg-surface-secondary overflow-x-auto rounded p-2 text-xs">
              {JSON.stringify(message, null, 2)}
            </pre>
          </li>
        ))}
      </ol>
    </details>
  );
}

function ScaleForm({
  catalogue,
  scale,
  onCalculate,
  onEdit,
  busy,
}: {
  catalogue: Catalogue;
  scale: Scale;
  onCalculate: (tool: string, args: object) => void;
  onEdit: () => void;
  busy: boolean;
}) {
  const [answers, setAnswers] = useState<Answers>({});
  const [grade, setGrade] = useState('');
  const mrsFields: string[] = [];
  if (scale === 'mrs') {
    let step: string | number | undefined = 'alive';
    while (typeof step === 'string') {
      mrsFields.push(step);
      const answer: boolean | undefined = answers[step];
      if (answer === undefined) {
        break;
      }
      const branch: [string | number, string | number] = catalogue.mrs.branches[step];
      step = branch[answer ? 0 : 1];
    }
  }

  function updateAnswer(field: string, value: boolean | undefined) {
    onEdit();
    setAnswers((previous) => {
      const next = scale === 'mrs'
        ? Object.fromEntries(mrsFields.slice(0, mrsFields.indexOf(field)).map((key) => [key, previous[key]]))
        : { ...previous };
      if (value === undefined) {
        delete next[field];
      } else {
        next[field] = value;
      }
      return next;
    });
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (scale === 'mrs') {
      onCalculate('score_mrs', answers);
    } else if (scale === 'rmi') {
      onCalculate('score_rmi', { answers: catalogue.rmi.items.map((_, index) => answers[index] ?? null) });
    } else if (grade !== '') {
      onCalculate('explain_shrm', { grade: Number(grade) });
    }
  }

  return (
    <form className="space-y-3" aria-label={catalogue[scale].title} onSubmit={submit}>
      <fieldset disabled={busy} className="space-y-3">
        {scale === 'mrs' && mrsFields.map((field) => (
          <BooleanField
            key={field}
            label={catalogue.mrs.questions[field]}
            value={answers[field]}
            onChange={(value) => updateAnswer(field, value)}
          />
        ))}
        {scale === 'rmi' && catalogue.rmi.items.map((item, index) => (
          <BooleanField
            key={item}
            label={`${index + 1}. ${item}`}
            value={answers[index]}
            onChange={(value) => updateAnswer(String(index), value)}
          />
        ))}
        {scale === 'shrm' && (
          <label className="block space-y-1 text-sm">
            <span>Подтверждённая градация ШРМ для взрослого с нарушением функций ЦНС</span>
            <select className={selectClass} value={grade} onChange={(event) => { onEdit(); setGrade(event.target.value); }}>
              <option value="">Выберите градацию</option>
              {catalogue.shrm.grades.map((description, index) => (
                <option key={description} value={index}>{index} · {description}</option>
              ))}
            </select>
          </label>
        )}
      </fieldset>
      <a
        href={catalogue[scale].source}
        target="_blank"
        rel="noreferrer"
        className="text-text-secondary block text-sm underline underline-offset-2"
      >
        {scale === 'shrm' ? 'Критерии в приложении № 1 к приказу 788н' : 'Источник методики'}
      </a>
      <Button type="submit" disabled={busy || (scale === 'shrm' && grade === '')} className="w-full">
        {scale === 'shrm' ? 'Расшифровать' : 'Рассчитать'}
      </Button>
    </form>
  );
}

function TransportPanel({ transport }: { transport: Transport }) {
  const [scale, setScale] = useState<Scale>('mrs');
  const [catalogue, setCatalogue] = useState<Catalogue>();
  const [result, setResult] = useState<Calculation>();
  const [trace, setTrace] = useState<Packet[]>([]);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState('');
  const pending = useRef<AbortController | null>(null);

  const execute = useCallback(async <T,>(tool: string, args: object, save: (data: T) => void) => {
    pending.current?.abort();
    const controller = new AbortController();
    pending.current = controller;
    setBusy(true);
    setTrace([]);
    setError('');
    try {
      const response = await callTool<T>(transport, tool, args, controller.signal);
      if (controller.signal.aborted) {
        return;
      }
      setTrace(response.trace ?? []);
      if (response.status !== 'ok' || !response.data) {
        throw new Error(response.message ?? 'MCP-вызов не удался.');
      }
      save(response.data);
    } catch (cause) {
      if (!controller.signal.aborted) {
        setError(cause instanceof Error ? cause.message : 'MCP-вызов не удался.');
      }
    } finally {
      if (!controller.signal.aborted) {
        setBusy(false);
      }
    }
  }, [transport]);

  useEffect(() => {
    setResult(undefined);
    void execute<Catalogue>('list_rehab_scales', {}, setCatalogue);
    return () => pending.current?.abort();
  }, [execute]);

  return (
    <div className="space-y-4">
      {catalogue && (
        <>
          <label className="block space-y-1 text-sm">
            <span>Шкала</span>
            <select
              className={selectClass}
              value={scale}
              disabled={busy}
              onChange={(event) => {
                setScale(event.target.value as Scale);
                setResult(undefined);
                setTrace([]);
                setError('');
              }}
            >
              {(Object.keys(catalogue) as Scale[]).map((key) => (
                <option key={key} value={key}>{catalogue[key].title}</option>
              ))}
            </select>
          </label>
          <ScaleForm
            key={scale}
            catalogue={catalogue}
            scale={scale}
            busy={busy}
            onEdit={() => setResult(undefined)}
            onCalculate={(tool, args) => {
              setResult(undefined);
              void execute<Calculation>(tool, args, setResult);
            }}
          />
        </>
      )}
      <div aria-live="polite" aria-busy={busy} className="space-y-2 text-sm">
        {busy && <p className="text-text-secondary">Ожидание ответа MCP…</p>}
        {error && <p role="alert">{error}</p>}
        {error && !catalogue && (
          <Button type="button" variant="outline" onClick={() => void execute<Catalogue>('list_rehab_scales', {}, setCatalogue)}>
            Повторить подключение
          </Button>
        )}
        {result?.status === 'ok' && (
          <div className="border-border-light bg-surface-primary space-y-1 rounded-lg border p-3">
            <p className="text-2xl font-semibold tabular-nums">{result.score} / {result.maximum}</p>
            <p>{result.description}</p>
          </div>
        )}
        {result?.status === 'incomplete' && (
          <div className="space-y-1">
            <p className="font-medium">Уточните ответы</p>
            <ul className="list-disc space-y-1 ps-4">
              {result.questions?.map((question) => <li key={question}>{question}</li>)}
            </ul>
          </div>
        )}
      </div>
      <Inspector trace={trace} />
    </div>
  );
}

export default function RehabMcpPanel() {
  const [transport, setTransport] = useState<Transport>('stdio');
  return (
    <section aria-label="Шкалы MCP" className="space-y-4 p-3">
      <h2 className="text-base font-semibold">Шкалы MCP</h2>
      <label className="block space-y-1 text-sm">
        <span>Транспорт</span>
        <select
          className={selectClass}
          value={transport}
          onChange={(event) => setTransport(event.target.value as Transport)}
        >
          <option value="stdio">stdio · локальный процесс</option>
          <option value="sse">SSE · локальный порт</option>
        </select>
      </label>
      <TransportPanel transport={transport} />
    </section>
  );
}
