import { useRef, useState } from 'react';
import { useAtom } from 'jotai';
import { Brain, Paperclip, Search } from 'lucide-react';
import { Link, useLocation } from 'react-router-dom';
import { Button, OGDialog, OGDialogContent, OGDialogHeader, OGDialogTitle } from '@librechat/client';
import { pendingManualSkillsByConvoId, useChatContext } from '@librechat/chat/react';
import { Constants, request } from 'librechat-data-provider';

const HARNESS = 'icf-harness';

export async function clinicalText(action: 'prepare' | 'redact', body: string | File) {
  const response = await request.authenticatedFetch('/api/icfbot/' + action, {
    method: 'POST',
    headers:
      typeof body === 'string'
        ? { 'Content-Type': 'application/json' }
        : {
            'Content-Type': 'application/octet-stream',
            'X-ICFBot-Filename': encodeURIComponent(body.name),
          },
    body: typeof body === 'string' ? JSON.stringify({ text: body }) : body,
  });
  const data = await response.json();
  if (!response.ok || typeof data.text !== 'string') {
    throw new Error(data.error?.message ?? 'Не удалось обработать текст.');
  }
  return data.text as string;
}

export default function ClinicalDocument({
  disabled,
  onInsert,
}: {
  disabled: boolean;
  onInsert: (text: string) => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [text, setText] = useState<string | null>(null);
  const [status, setStatus] = useState('');
  const location = useLocation();
  const { conversation } = useChatContext();
  const [skills, setSkills] = useAtom(
    pendingManualSkillsByConvoId(conversation?.conversationId ?? Constants.NEW_CONVO),
  );
  const harness = skills.includes(HARNESS);

  async function load(file: File) {
    setBusy(true);
    setStatus('');
    setText(null);
    try {
      if (file.size > 20_000_000) {
        throw new Error('Максимальный размер файла — 20 МБ.');
      }
      setText(await clinicalText('prepare', file));
    } catch (error) {
      setStatus(error instanceof Error ? error.message : 'Не удалось обработать документ.');
    } finally {
      setBusy(false);
    }
  }

  async function insert() {
    if (!text?.trim()) return;
    setBusy(true);
    setStatus('');
    try {
      const clean = await clinicalText('redact', text);
      if (clean !== text.trim()) {
        setText(clean);
        setStatus('Текст изменён при проверке. Просмотрите его и нажмите кнопку ещё раз.');
        return;
      }
      onInsert(clean);
      setText(null);
      setOpen(false);
    } catch (error) {
      setStatus(error instanceof Error ? error.message : 'Не удалось проверить текст.');
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex flex-wrap items-center gap-1 px-4 pb-1">
      <Button type="button" variant="ghost" disabled={disabled} onClick={() => setOpen(true)}>
        <Paperclip className="mr-2 size-4" aria-hidden="true" />
        Документ
      </Button>
      <Link
        to="/research"
        state={{ from: location.pathname + location.search }}
        className="text-text-primary hover:bg-surface-hover focus-visible:ring-ring inline-flex h-9 items-center gap-2 rounded-lg px-3 text-sm font-medium focus-visible:ring-2 focus-visible:outline-none"
      >
        <Search className="size-4" aria-hidden="true" />
        Поиск
      </Link>
      <Button
        type="button"
        variant={harness ? 'secondary' : 'ghost'}
        aria-pressed={harness}
        disabled={disabled}
        onClick={() => setSkills((current) => current.includes(HARNESS)
          ? current.filter((skill) => skill !== HARNESS)
          : [...current, HARNESS])}
      >
        <Brain className="mr-2 size-4" aria-hidden="true" />
        МКФ · Harness
      </Button>
      <OGDialog open={open} onOpenChange={(next) => !busy && setOpen(next)}>
        <OGDialogContent title="Клинический документ" className="w-[calc(100%-2rem)] max-w-2xl">
          <OGDialogHeader>
            <OGDialogTitle>Клинический документ</OGDialogTitle>
          </OGDialogHeader>
          <div className="space-y-3" aria-busy={busy}>
            <input
              ref={inputRef}
              type="file"
              accept=".pdf,.png,.jpg,.jpeg,.txt,.json"
              className="hidden"
              onChange={(event) => {
                const file = event.currentTarget.files?.[0];
                event.currentTarget.value = '';
                if (file) void load(file);
              }}
            />
            <div className="flex flex-wrap items-center gap-2">
              <Button
                type="button"
                variant="outline"
                disabled={busy}
                onClick={() => inputRef.current?.click()}
              >
                Выбрать файл
              </Button>
              <span className="text-text-secondary text-sm">PDF, PNG, JPG, TXT, JSON · до 20 МБ</span>
            </div>
            {(busy || status) && <p role="status">{busy ? 'Обработка…' : status}</p>}
            {text !== null && (
              <label className="block space-y-2 text-sm">
                <span>Обезличенный текст</span>
                <textarea
                  className="border-border-medium bg-surface-primary h-[min(45vh,20rem)] w-full resize-y rounded-xl border p-3"
                  value={text}
                  onChange={(event) => setText(event.currentTarget.value)}
                  disabled={busy}
                />
                <span className="text-text-secondary">
                  Проверьте имена, учреждения, адреса и номера.
                </span>
              </label>
            )}
            <div className="flex justify-end gap-2">
              <Button type="button" variant="outline" disabled={busy} onClick={() => setOpen(false)}>
                Закрыть
              </Button>
              <Button type="button" disabled={busy || !text?.trim()} onClick={insert}>
                Вставить в сообщение
              </Button>
            </div>
          </div>
        </OGDialogContent>
      </OGDialog>
    </div>
  );
}
