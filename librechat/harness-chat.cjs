const MODE = 'icf-harness';

/**
 * Mark this one request to the local ICFBot bridge, keeping the native
 * LibreChat submission, message IDs, streaming and history intact.
 */
async function initializeHarnessTurn(options, initializeClient) {
  const skills = options.req.body?.manualSkills;
  const harness = Array.isArray(skills) && skills.includes(MODE);
  const result = await initializeClient(options);
  if (!harness) {
    return result;
  }

  const { client } = result;
  const owner = options.req.user?.id;
  const run = options.foregroundRunId?.replace(/-/g, '');
  if (client.options.endpoint !== 'ICFBot' || !owner || !/^[a-f0-9]{32}$/.test(run ?? '')) {
    throw new Error('Для режима «МКФ · Harness» выберите модель ICFBot.');
  }
  const model = client.options.agent.model_parameters;
  model.configuration = {
    ...model.configuration,
    defaultHeaders: {
      ...model.configuration?.defaultHeaders,
      'X-ICFBot-Harness-Owner': String(owner),
      'X-ICFBot-Harness-Run': run,
    },
  };
  return result;
}

module.exports = initializeHarnessTurn;
