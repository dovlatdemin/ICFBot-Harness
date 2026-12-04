const express = require('express');
const { requireJwtAuth } = require('~/server/middleware');

const router = express.Router();
router.use(requireJwtAuth);

router.post('/harness', async (req, res) => {
  const owner = req.user?.id;
  if (!owner) {
    return res.status(401).json({ error: { code: 'unauthorized' } });
  }
  const { operation, run_id, step, approved } = req.body ?? {};
  if (operation !== 'status' && operation !== 'resume') {
    return res.status(400).json({ error: { code: 'invalid_request' } });
  }
  try {
    const response = await fetch('http://127.0.0.1:18765/harness', {
      method: 'POST',
      headers: {
        Authorization: 'Bearer ' + process.env.ICFBOT_BRIDGE_KEY,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ owner: String(owner), operation, run_id, step, approved }),
      signal: AbortSignal.timeout(10_000),
    });
    return res.set('Cache-Control', 'no-store').status(response.status).json(await response.json());
  } catch {
    return res.status(502).json({ error: { code: 'service_error' } });
  }
});

for (const action of ['prepare', 'redact', 'research', 'rehab']) {
  router.post(
    '/' + action,
    express.raw({ type: 'application/octet-stream', limit: 20_000_000 }),
    async (req, res) => {
      const upload = action === 'prepare';
      const research = action === 'research';
      const rehab = action === 'rehab';
      const text = req.body?.[research ? 'query' : 'text'];
      if (!rehab && (upload ? !Buffer.isBuffer(req.body) : typeof text !== 'string')) {
        const message = research ? 'Введите поисковый запрос.' : 'Проверьте файл или текст.';
        return res.status(400).json({ error: { message } });
      }
      const data = rehab
        ? { transport: req.body?.transport, tool: req.body?.tool, arguments: req.body?.arguments }
        : research
          ? { source: req.body.source, query: text }
          : { text };
      try {
        const response = await fetch('http://127.0.0.1:18765/' + action, {
          method: 'POST',
          headers: {
            Authorization: 'Bearer ' + process.env.ICFBOT_BRIDGE_KEY,
            'Content-Type': upload ? 'application/octet-stream' : 'application/json',
            'X-ICFBot-Filename': req.get('X-ICFBot-Filename') || '',
          },
          body: upload ? req.body : JSON.stringify(data),
          signal: AbortSignal.timeout(rehab ? 15_000 : 120_000),
        });
        return res.set('Cache-Control', 'no-store').status(response.status).json(await response.json());
      } catch {
        const message = rehab
          ? 'Сервис реабилитационных шкал недоступен.'
          : research
            ? 'Сервис поиска недоступен.'
            : 'Сервис обработки документов недоступен.';
        return res.status(502).json({ error: { message } });
      }
    },
  );
}

module.exports = router;
