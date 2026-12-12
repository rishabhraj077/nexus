import { GoogleGenAI, ThinkingLevel } from '@google/genai';
import dotenv from 'dotenv';
import express, { type Request, type Response } from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = 3000;

let cachedAi: GoogleGenAI | null = null;
let cachedTtsAi: GoogleGenAI | null = null;

function getAiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured in the environment.');
  }
  if (!cachedAi) {
    cachedAi = new GoogleGenAI({
      apiKey,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return cachedAi;
}

function getTtsClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured in the environment.');
  }
  if (!cachedTtsAi) {
    cachedTtsAi = new GoogleGenAI({
      apiKey,
      apiVersion: 'v1beta',
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return cachedTtsAi;
}

interface ChatHistoryTurn {
  role: 'user' | 'assistant';
  text: string;
}

interface ExternalProviderConfig {
  id: string;
  name: string;
  kind: 'openai' | 'anthropic' | 'groq' | 'openrouter' | 'custom';
  apiKey: string;
  model: string;
  baseUrl?: string;
}

interface ChatRequestBody {
  assistantName?: string;
  assistantRole?: string;
  personality?: string;
  message?: string;
  history?: ChatHistoryTurn[];
  imageBase64?: string;
  imageMimeType?: string;
  reasoningDepth?: 'low' | 'medium' | 'high';
  stream?: boolean;
  todoContext?: string;
  inboxContext?: string;
  externalProvider?: ExternalProviderConfig | null;
}

interface MultiChatRequestBody {
  assistantName?: string;
  personality?: string;
  message?: string;
  providers?: ExternalProviderConfig[];
  includeBuiltInGemini?: boolean;
}

interface TtsRequestBody {
  text?: string;
  voiceName?: string;
  voiceStyle?: string;
}

function mapThinkingLevel(depth?: string): ThinkingLevel {
  if (depth === 'high') return ThinkingLevel.HIGH;
  if (depth === 'medium') return ThinkingLevel.MEDIUM;
  return ThinkingLevel.LOW;
}

function buildSystemInstruction(
  assistantName: string,
  assistantRole: string,
  personality: string,
  todoContext?: string,
  inboxContext?: string,
): string {
  const lines = [
    `You are ${assistantName} (${assistantRole}) inside NEXUS.`,
    `Personality & Behavior: ${personality}`,
    `Always be fast, punchy, expressive, and natural in the user's language (Hinglish/English). Use expressive emojis naturally in your replies to show real emotion.`,
    `CRITICAL FORMAT RULE: Start EVERY single reply with a short hidden mood tag on the first line in this exact format: [[MOOD: <single_emoji> | <1-2 word mood>]] (for example: [[MOOD: ❤️ | Loving]], [[MOOD: 😎 | Confident]], [[MOOD: 🔥 | Fired Up]], [[MOOD: 🧠 | Analytical]], [[MOOD: 😏 | Playful]], [[MOOD: 😠 | Serious]]). Then write your reply right after it.`,
  ];
  if (todoContext) lines.push(`User To-Do List:\n${todoContext}`);
  if (inboxContext) lines.push(`Unread Inbox:\n${inboxContext}`);
  return lines.join('\n\n');
}

function formatErrorMessage(err: unknown): { status: number; message: string } {
  const raw = err instanceof Error ? err.message : String(err);
  if (raw.includes('GEMINI_API_KEY is not configured')) {
    return {
      status: 500,
      message: 'Built-in Gemini key is not set in Settings > Secrets.',
    };
  }
  if (raw.includes('403') || raw.includes('PERMISSION_DENIED') || raw.includes('API_KEY_INVALID')) {
    return {
      status: 403,
      message: 'API key permission denied or invalid.',
    };
  }
  if (raw.includes('429') || raw.includes('RESOURCE_EXHAUSTED')) {
    return {
      status: 429,
      message: 'API quota reached. Please wait a moment or switch provider.',
    };
  }
  return { status: 500, message: raw || 'Failed to generate response.' };
}

async function callExternalProvider(
  provider: ExternalProviderConfig,
  systemInstruction: string,
  message: string,
  history: ChatHistoryTurn[],
): Promise<string> {
  if (provider.kind === 'anthropic') {
    const endpoint = provider.baseUrl?.trim() || 'https://api.anthropic.com/v1/messages';
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-api-key': provider.apiKey,
        'anthropic-version': '2023-06-01',
      },
      body: JSON.stringify({
        model: provider.model || 'claude-3-5-sonnet-latest',
        max_tokens: 1024,
        system: systemInstruction,
        messages: [
          ...history.map((h) => ({
            role: h.role === 'assistant' ? 'assistant' : 'user',
            content: h.text,
          })),
          { role: 'user', content: message },
        ],
      }),
    });
    const data = (await res.json()) as {
      content?: Array<{ text?: string }>;
      error?: { message?: string };
    };
    if (!res.ok) throw new Error(data.error?.message || `Anthropic error (${res.status})`);
    return data.content?.[0]?.text || '';
  }

  // OpenAI-compatible (OpenAI, Groq, OpenRouter, Custom/Ollama)
  const defaultBase: Record<string, string> = {
    openai: 'https://api.openai.com/v1/chat/completions',
    groq: 'https://api.groq.com/openai/v1/chat/completions',
    openrouter: 'https://openrouter.ai/api/v1/chat/completions',
    custom: 'http://127.0.0.1:11434/v1/chat/completions',
  };
  const endpoint = provider.baseUrl?.trim() || defaultBase[provider.kind] || defaultBase.openai;

  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
  };
  if (provider.apiKey?.trim()) {
    headers.Authorization = `Bearer ${provider.apiKey.trim()}`;
  }

  const res = await fetch(endpoint, {
    method: 'POST',
    headers,
    body: JSON.stringify({
      model: provider.model || 'gpt-4o-mini',
      messages: [
        { role: 'system', content: systemInstruction },
        ...history.map((h) => ({
          role: h.role === 'assistant' ? 'assistant' : 'user',
          content: h.text,
        })),
        { role: 'user', content: message },
      ],
    }),
  });

  const data = (await res.json()) as {
    choices?: Array<{ message?: { content?: string } }>;
    error?: { message?: string };
  };
  if (!res.ok) throw new Error(data.error?.message || `${provider.name} error (${res.status})`);
  return data.choices?.[0]?.message?.content || '';
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '15mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({ ok: true, timestamp: Date.now() });
  });

  // Fast single-hop streaming chat (Built-in Gemini or User-connected External AI Provider)
  app.post('/api/chat', async (req: Request, res: Response) => {
    const body = (req.body || {}) as ChatRequestBody;
    const message = (body.message || '').trim();
    const hasImage = Boolean(body.imageBase64 && body.imageMimeType);

    if (!message && !hasImage) {
      res.status(400).json({ error: 'Message or image is required.' });
      return;
    }

    const assistantName = body.assistantName || 'Devil';
    const assistantRole = body.assistantRole || 'Master AI';
    const personality = body.personality || 'Sharp, loyal, expressive command AI.';
    const systemInstruction = buildSystemInstruction(
      assistantName,
      assistantRole,
      personality,
      body.todoContext,
      body.inboxContext,
    );

    const history = Array.isArray(body.history) ? body.history.slice(-10) : [];
    const wantStream = body.stream !== false;

    // Route to external provider if selected & no image (or text query)
    if (body.externalProvider && !hasImage) {
      try {
        const text = await callExternalProvider(
          body.externalProvider,
          systemInstruction,
          message,
          history,
        );
        if (!wantStream) {
          res.json({ text });
          return;
        }
        res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
        res.setHeader('Cache-Control', 'no-cache, no-transform');
        res.write(`data: ${JSON.stringify({ text })}\n\n`);
        res.write(`data: ${JSON.stringify({ done: true })}\n\n`);
        res.end();
        return;
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'External provider failed.';
        if (wantStream) {
          res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
          res.write(`data: ${JSON.stringify({ error: msg })}\n\n`);
          res.end();
        } else {
          res.status(500).json({ error: msg });
        }
        return;
      }
    }

    const contents: Array<{
      role: 'user' | 'model';
      parts: Array<{ text?: string; inlineData?: { mimeType: string; data: string } }>;
    }> = [];

    for (const turn of history) {
      if (!turn.text?.trim()) continue;
      contents.push({
        role: turn.role === 'assistant' ? 'model' : 'user',
        parts: [{ text: turn.text }],
      });
    }

    const currentParts: Array<{
      text?: string;
      inlineData?: { mimeType: string; data: string };
    }> = [];

    if (body.imageBase64 && body.imageMimeType) {
      currentParts.push({
        inlineData: { mimeType: body.imageMimeType, data: body.imageBase64 },
      });
    }

    currentParts.push({
      text: message || 'Analyze this screen capture and tell me what stands out.',
    });
    contents.push({ role: 'user', parts: currentParts });

    const thinkingLevel = mapThinkingLevel(body.reasoningDepth);

    try {
      const ai = getAiClient();

      if (!wantStream) {
        const response = await ai.models.generateContent({
          model: 'gemini-4-hydrogen',
          contents,
          config: { systemInstruction, thinkingConfig: { thinkingLevel } },
        });
        res.json({ text: response.text || '' });
        return;
      }

      res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
      res.setHeader('Cache-Control', 'no-cache, no-transform');
      res.setHeader('Connection', 'keep-alive');

      const streamResult = await ai.models.generateContentStream({
        model: 'gemini-4-hydrogen',
        contents,
        config: { systemInstruction, thinkingConfig: { thinkingLevel } },
      });

      for await (const chunk of streamResult) {
        const text = chunk.text || '';
        if (text) {
          res.write(`data: ${JSON.stringify({ text })}\n\n`);
        }
      }

      res.write(`data: ${JSON.stringify({ done: true })}\n\n`);
      res.end();
    } catch (err) {
      const formatted = formatErrorMessage(err);
      if (res.headersSent) {
        res.write(`data: ${JSON.stringify({ error: formatted.message })}\n\n`);
        res.end();
      } else {
        res.status(formatted.status).json({ error: formatted.message });
      }
    }
  });

  // Parallel Multi-AI Execution ("ek saath kai api ai ke chla skun")
  app.post('/api/chat-multi', async (req: Request, res: Response) => {
    const body = (req.body || {}) as MultiChatRequestBody;
    const message = (body.message || '').trim();
    if (!message) {
      res.status(400).json({ error: 'Message is required.' });
      return;
    }

    const assistantName = body.assistantName || 'Devil';
    const personality = body.personality || 'Sharp, concise, expressive AI.';
    const sys = buildSystemInstruction(assistantName, 'Multi-AI Council', personality);
    const providers = Array.isArray(body.providers) ? body.providers : [];

    const tasks: Array<Promise<{ providerName: string; model: string; text?: string; error?: string; ms: number }>> = [];

    if (body.includeBuiltInGemini !== false) {
      tasks.push(
        (async () => {
          const t0 = Date.now();
          try {
            const ai = getAiClient();
            const r = await ai.models.generateContent({
              model: 'gemini-4-hydrogen',
              contents: message,
              config: {
                systemInstruction: sys,
                thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
              },
            });
            return {
              providerName: 'NEXUS Core (Gemini 4)',
              model: 'gemini-4-hydrogen',
              text: r.text || '',
              ms: Date.now() - t0,
            };
          } catch (err) {
            return {
              providerName: 'NEXUS Core (Gemini 4)',
              model: 'gemini-4-hydrogen',
              error: formatErrorMessage(err).message,
              ms: Date.now() - t0,
            };
          }
        })(),
      );
    }

    for (const p of providers) {
      tasks.push(
        (async () => {
          const t0 = Date.now();
          try {
            const text = await callExternalProvider(p, sys, message, []);
            return {
              providerName: p.name,
              model: p.model,
              text,
              ms: Date.now() - t0,
            };
          } catch (err) {
            return {
              providerName: p.name,
              model: p.model,
              error: err instanceof Error ? err.message : 'Request failed',
              ms: Date.now() - t0,
            };
          }
        })(),
      );
    }

    const results = await Promise.all(tasks);
    res.json({ results });
  });

  // Agent Neural TTS using Gemini 3.8 Flash Lite TTS
  app.post('/api/tts', async (req: Request, res: Response) => {
    const body = (req.body || {}) as TtsRequestBody;
    const rawText = (body.text || '')
      .replace(/\[\[MOOD:[^\]]+\]\]/g, '')
      .replace(/```[\s\S]*?```/g, ' Code snippet omitted. ')
      .replace(/[*_`#>-]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim()
      .slice(0, 650);

    if (!rawText) {
      res.status(400).json({ error: 'Text is required.' });
      return;
    }

    const allowedVoices = ['Puck', 'Charon', 'Kore', 'Fenrir', 'Zephyr'];
    const voiceName = allowedVoices.includes(body.voiceName || '')
      ? (body.voiceName as string)
      : 'Fenrir';

    try {
      const ttsAi = getTtsClient();
      const response = await ttsAi.models.generateContent({
        model: 'gemini-3.8-flash-lite-tts',
        contents: [
          {
            role: 'user',
            parts: [
              {
                text: rawText,
                speechMetadata: {
                  style: body.voiceStyle || 'Expressive, crisp futuristic AI voice',
                },
              },
            ],
          },
        ],
        config: {
          responseModalities: ['AUDIO'],
          speechConfig: {
            voiceConfig: { prebuiltVoiceConfig: { voiceName } },
          },
        },
      });

      const base64Audio =
        response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
      if (!base64Audio) {
        res.status(502).json({ error: 'No audio returned.' });
        return;
      }
      res.json({ audioBase64: base64Audio, mimeType: 'audio/wav' });
    } catch (err) {
      const formatted = formatErrorMessage(err);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*splat', (_req: Request, res: Response) => {
      const indexHtml = path.join(distDir, 'index.html');
      if (fs.existsSync(indexHtml)) {
        res.sendFile(indexHtml);
      } else {
        res.status(404).send('Build output not found.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`NEXUS Command Center listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start NEXUS server:', err);
  process.exit(1);
});
