export async function generateTokens(prompt, vibePayload, { signal, model } = {}) {
  const response = await fetch("/api/ollama/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({
      model,
      messages: [
        {
          role: "system",
          content: "Write exactly 20 unique English words as one vivid first-person sentence inspired by the prompt and visible-expression signals. Treat the signals as impressions, not diagnoses or knowledge of a person's inner state. Return only the sentence."
        },
        {
          role: "user",
          content: JSON.stringify({ prompt, vibe: vibePayload })
        }
      ],
      stream: false,
      logprobs: true,
      top_logprobs: 1,
      options: {
        num_predict: 128,
        repeat_penalty: 1.2,
        temperature: 0.8
      }
    })
  });

  const result = await response.json();
  if (!response.ok) {
    throw new Error(result.error || `Ollama returned ${response.status}`);
  }

  if (!Array.isArray(result.logprobs)) {
    throw new Error("Ollama did not return token log probabilities.");
  }

  return result.logprobs.map((token) => {
    if (typeof token.token !== "string" || !Number.isFinite(token.logprob)) {
      throw new Error("Ollama returned an invalid token log probability.");
    }

    return {
      text: token.token,
      confidence: Math.max(0, Math.min(1, Math.exp(token.logprob)))
    };
  });
}
