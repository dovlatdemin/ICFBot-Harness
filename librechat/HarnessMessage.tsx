import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { request } from 'librechat-data-provider';
import { Button } from '@librechat/client';

import { useMessageContext } from '~/Providers/MessageContext';
import { useAuthContext } from '~/hooks';

type Code = { code: string; title: string; fragment_ids: string[] };
type Fact = { fact: string; status: 'ok' | 'not_in_base' | 'no_code'; codes: Code[] };
type Dispute = {
  code: string;
  title: string;
  fact: string;
  reason: string;
  evidence: { fragment_id: string; text: string }[];
};
type Trace = { step: number; tool: string; result: { status: string }; stop_reason: string | null };
type Pending = { kind: 'tool'; tool: string; queries: string[] } | { kind: 'review'; cases: Dispute[] };
type Run =
  | { status: 'running' }
  | { step: number; trace: Trace[]; stop_reason: string | null } & (
      | { status: 'done'; answer: Fact[] }
      | { status: 'stopped' }
      | { status: 'paused'; pending: Pending }
    );
type Operation =
  | { operation: 'status'; run_id: string }
  | { operation: 'resume'; run_id: string; step: number; approved: boolean };

const stopMessages: Record<string, string> = {
  red_flag: 'Обнаружен тревожный признак. Кодирование остановлено.',
  out_of_scope: 'Запрос выходит за рамки МКФ-кодирования.',
  pii_detected: 'Обнаружены персональные данные.',
  no_functional_facts: 'Дополните выписку сведениями о функционировании.',
  not_in_base: 'Нет в базе.',
  max_steps: 'Исчерпан лимит шагов.',
  tool_unavailable: 'Справочник недоступен. Проверьте подключение и параметры ВОЗ.',
  permission_denied: 'Вызов инструмента запрещён.',
};
const requestMessages: Record<string, string> = {
  invalid_request: 'Проверьте модель и текст выписки.',
  model_unconfigured: 'Добавьте ключ выбранной модели в .env.',
  run_not_found: 'Состояние прогона истекло или сервер перезапустился.',
  stale_decision: 'Состояние изменилось. Обновите статус прогона.',
  busy: 'Сервис занят. Повторите попытку.',
};

async function exchange(operation: Operation, signal?: AbortSignal): Promise<Run> {
  const response = await request.authenticatedFetch('/api/icfbot/harness', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(operation),
    signal,
  });
  const result = await response.json();
  if (!response.ok) {
    throw new Error(requestMessages[result.error?.code] ?? 'Сервис МКФ-кодирования временно недоступен.');
  }
  return result;
}

function RunView({ run, busy, onDecision }: { run: Run; busy: boolean; onDecision: (approved: boolean) => void }) {
  if (run.status === 'running') {
    return <p role="status">Выполняется МКФ-кодирование…</p>;
  }
  return (
    <div className="space-y-4">
      {run.status === 'stopped' && (
        <div role="alert" className="border-border-medium rounded-lg border p-3">
          <p className="font-medium">Остановка на шаге {run.step} · <code>{run.stop_reason}</code></p>
          <p className="text-sm">{stopMessages[run.stop_reason ?? ''] ?? 'Прогон остановлен.'}</p>
        </div>
      )}
      {run.status === 'paused' && (
        <div className="border-border-medium space-y-3 rounded-lg border p-3">
          <p role="status" className="font-medium">Пауза на шаге {run.step} · <code>ask</code></p>
          {run.pending.kind === 'tool' ? (
            <p className="text-sm">Разрешить {run.pending.tool}? {run.pending.queries.join(', ')}</p>
          ) : (
            <>
              <p className="text-sm">Верификатор отклонил следующие варианты. Включить их в результат?</p>
              {run.pending.cases.map((item, index) => (
                <div key={index} className="bg-surface-secondary space-y-1 rounded-lg p-2 text-sm">
                  <p className="font-medium">{item.code} — {item.title}</p>
                  <p>{item.reason}</p>
                  <p>{item.fact}</p>
                  {item.evidence.map((fragment) => (
                    <p key={fragment.fragment_id}>[{fragment.fragment_id}] {fragment.text}</p>
                  ))}
                </div>
              ))}
            </>
          )}
          <div className="flex flex-wrap gap-2">
            <Button type="button" disabled={busy} onClick={() => onDecision(true)}>Разрешить</Button>
            <Button type="button" variant="outline" disabled={busy} onClick={() => onDecision(false)}>Отклонить</Button>
          </div>
        </div>
      )}
      {run.status === 'done' && (
        <ul className="divide-border-light divide-y" aria-label="Результаты МКФ-кодирования">
          {run.answer.map((item, index) => (
            <li key={index} className="space-y-2 py-3">
              <p className="font-medium">{item.fact}</p>
              {item.status === 'not_in_base' && <p className="text-sm">Нет в базе.</p>}
              {item.status === 'no_code' && <p className="text-sm">Подходящий код не подтверждён.</p>}
              {item.codes.map((code, rank) => (
                <p key={code.code} className="text-sm">
                  {rank === 0 ? 'Основной' : 'Альтернатива'} · <code>{code.code}</code> — {code.title}
                  {' '}{code.fragment_ids.map((id) => '[' + id + ']').join(', ')}
                </p>
              ))}
            </li>
          ))}
        </ul>
      )}
      {run.trace.length > 0 && (
        <details className="border-border-light border-t pt-3">
          <summary className="cursor-pointer text-sm font-medium">Трасса Harness</summary>
          <ol className="mt-2 space-y-2">
            {run.trace.map((row) => (
              <li key={row.step}>
                <details className="text-sm">
                  <summary className="cursor-pointer">{row.step} · {row.tool} · {row.stop_reason ?? row.result.status}</summary>
                  <pre className="bg-surface-secondary overflow-x-auto rounded p-2 text-xs">
                    {JSON.stringify(row, null, 2)}
                  </pre>
                </details>
              </li>
            ))}
          </ol>
        </details>
      )}
    </div>
  );
}

export default function HarnessMessage({ runId }: { runId: string }) {
  const { user } = useAuthContext();
  const { messageId } = useMessageContext();
  const valid = /^[a-f0-9]{32}$/.test(runId) && messageId?.replace(/-/g, '') === runId;
  const queryClient = useQueryClient();
  const key = ['icf-harness', user?.id, runId];
  const run = useQuery(key, ({ signal }) => exchange({ operation: 'status', run_id: runId }, signal), {
    enabled: valid && Boolean(user?.id),
    refetchInterval: (state) => state?.status === 'running' ? 1000 : false,
    refetchOnWindowFocus: false,
    retry: false,
  });
  const mutation = useMutation((operation: Operation) => exchange(operation));
  const error = mutation.error ?? run.error;

  async function decide(approved: boolean) {
    if (mutation.isLoading || run.data?.status !== 'paused') return;
    try {
      await queryClient.cancelQueries(key);
      const result = await mutation.mutateAsync({
        operation: 'resume', run_id: runId, step: run.data.step, approved,
      });
      queryClient.setQueryData(key, result);
    } catch {
      void run.refetch();
    }
  }

  if (!valid) return null;
  return (
    <section aria-label="МКФ · Harness" className="rr-block border-border-medium my-2 space-y-3 rounded-lg border p-3">
      <p className="text-sm font-semibold">МКФ · Harness</p>
      {error instanceof Error && <p role="alert" className="text-sm">{error.message}</p>}
      {run.isInitialLoading && <p role="status">Загрузка прогона…</p>}
      {run.data && <RunView run={run.data} busy={mutation.isLoading} onDecision={(value) => void decide(value)} />}
      {run.isError && <Button type="button" variant="outline" onClick={() => void run.refetch()}>Обновить статус</Button>}
    </section>
  );
}
