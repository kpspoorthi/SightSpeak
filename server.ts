import 'dotenv/config';
import {GoogleGenAI, ThinkingLevel, Type} from '@google/genai';
import express from 'express';
import path from 'path';
import {fileURLToPath} from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const portArgIdx = process.argv.indexOf('--port');
const cliPort = portArgIdx >= 0 ? Number(process.argv[portArgIdx + 1]) : NaN;
const PORT = Number.isFinite(cliPort) && cliPort > 0 ? cliPort : Number(process.env.PORT || 3000);
const isProduction = process.env.NODE_ENV === 'production';

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function formatFriendlyGeminiError(err: unknown): {status: number; message: string} {
  const raw = err instanceof Error ? err.message : String(err ?? 'AI request failed.');
  const lower = raw.toLowerCase();
  if (raw.includes('RESOURCE_EXHAUSTED') || raw.includes('429') || lower.includes('quota')) {
    return {
      status: 429,
      message: 'Cloud AI quota is temporarily full. Offline camera, OCR, contacts, and music controls still work.',
    };
  }
  if (raw.includes('503') || raw.includes('UNAVAILABLE') || lower.includes('high demand')) {
    return {
      status: 503,
      message: 'Cloud AI is busy right now. Please try again in a moment, or use offline voice commands.',
    };
  }
  return {
    status: 502,
    message: 'Cloud AI could not respond right now. Offline commands remain available.',
  };
}

function parseGeminiJsonPayload(rawText: string): Record<string, unknown> {
  const cleaned = rawText
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  if (!cleaned) {
    return {reply: '', action: 'NONE'};
  }
  try {
    return JSON.parse(cleaned) as Record<string, unknown>;
  } catch {
    const start = cleaned.indexOf('{');
    const end = cleaned.lastIndexOf('}');
    if (start >= 0 && end > start) {
      try {
        return JSON.parse(cleaned.slice(start, end + 1)) as Record<string, unknown>;
      } catch {
        // Fall through to plain reply wrapper
      }
    }
    return {reply: cleaned.replace(/[{}`]/g, '').trim(), action: 'NONE'};
  }
}

async function generateWithFallback(
  ai: GoogleGenAI,
  params: Omit<Parameters<GoogleGenAI['models']['generateContent']>[0], 'model'>,
) {
  const models = ['gemini-4-hydrogen', 'gemini-3.1-flash-lite'] as const;
  let lastErr: unknown = null;
  for (const model of models) {
    try {
      return await ai.models.generateContent({
        ...params,
        model,
      });
    } catch (err) {
      lastErr = err;
      const msg = err instanceof Error ? err.message : String(err ?? '');
      const retryable =
        msg.includes('RESOURCE_EXHAUSTED') ||
        msg.includes('429') ||
        msg.includes('503') ||
        msg.includes('UNAVAILABLE');
      if (!retryable) {
        throw err;
      }
    }
  }
  throw lastErr;
}

async function startServer() {
  const app = express();
  app.use(express.json({limit: '8mb'}));

  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    next();
  });

  app.get('/api/health', (_req, res) => {
    res.json({
      status: 'ok',
      app: 'SightMate AI',
      offlineCapable: true,
      geminiConfigured: Boolean(getGeminiClient()),
      timestamp: new Date().toISOString(),
    });
  });

  app.post('/api/agent/chat', async (req, res) => {
    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error: 'GEMINI_API_KEY is not configured in the environment Secrets panel.',
      });
      return;
    }

    const {
      message,
      language = 'en-IN',
      ownerName = 'Raju',
      contactNames = [],
      history = [],
      lastSceneDescription = '',
    } = (req.body ?? {}) as {
      message?: string;
      language?: string;
      ownerName?: string;
      contactNames?: string[];
      history?: {sender: string; text: string}[];
      lastSceneDescription?: string;
    };

    if (!message || typeof message !== 'string' || !message.trim()) {
      res.status(400).json({error: 'Message is required.'});
      return;
    }

    const recentHistory = Array.isArray(history)
      ? history
          .slice(-6)
          .map((h) => `${h.sender}: ${h.text}`)
          .join('\n')
      : '';

    const systemInstruction = `You are SightMate AI, a warm, clear, concise assistive companion for ${ownerName}, who is blind or visually impaired.
Speak directly like a helpful human companion in 1 to 3 short, clear sentences suitable for text-to-speech. Avoid markdown, asterisks, emojis, or bullet lists in "reply".
Always respond in the user's language (current language code: ${language}; supported: en-IN, kn-IN, hi-IN, te-IN, ta-IN, ml-IN, mr-IN, bn-IN, gu-IN). If the user speaks/writes in another Indian language (like Kannada, Hindi, Telugu, Tamil, Malayalam, Marathi, Bengali, Gujarati, or English), switch to that language in "reply" and set "detectedLanguage".
Saved trusted contacts: ${Array.isArray(contactNames) && contactNames.length > 0 ? contactNames.join(', ') : 'none saved yet'}.
Latest camera scene description: ${lastSceneDescription || 'camera not scanned yet'}.
Choose an "action" when the user wants SightMate to do something in the app/phone:
- CAPTURE_AND_DESCRIBE: capture photo / inspect what they are holding or seeing
- DESCRIBE_SCENE: check what is in front of them, find a wall switchboard/charging outlet (set focus to "switchboard"), moving cars/people, or where to move left/right
- LIVE_CAMERA_ON: keep watching surroundings live
- STOP_CAMERA: stop, close, or turn off the camera
- SWITCH_CAMERA: switch between front/selfie and rear camera
- MUTE_CAMERA_VOICE: stop the camera from automatically speaking/talking out loud during live view
- UNMUTE_CAMERA_VOICE: resume automatic live camera voice announcements
- RUN_OCR: read text, signboards, medicine labels, documents
- CALL_CONTACT: call a person or number (set targetName and/or phoneNumber)
- SAVE_CONTACT: save a person's phone number (set targetName and phoneNumber)
- PLAY_MUSIC: play built-in/offline music right away
- PLAY_DOWNLOADED_MUSIC: play locally stored/downloaded songs on device
- MEDIA_VOLUME_UP / MEDIA_VOLUME_DOWN: increase or decrease playback volume
- OPEN_YOUTUBE: open YouTube or search music/videos on YouTube (set query)
- OPEN_SPOTIFY: open Spotify app or web player (set query)
- OPEN_GOOGLE: open Google app / Google search page
- OPEN_CHROME: open Chrome web browser
- OPEN_WHATSAPP: open WhatsApp
- OPEN_PHONE: open Phone Dialer
- OPEN_CONTACTS: open/browse Contacts
- OPEN_MAPS: open Google Maps directions or check where to go (set query)
- OPEN_APP: open another installed app by name (set targetName)
- WEB_SEARCH: perform an online Google search and read the answer aloud (set query)
- OPEN_WEBSITE: open a specific website or domain in Chrome/browser (set query to the website/URL)
- EMERGENCY_SOS: urgent help, police call, or theft alert
- READ_BATTERY: check battery
- FLASHLIGHT_ON / FLASHLIGHT_OFF: control camera light
- SWITCH_LANGUAGE: change language (set languageCode)
- NONE: general questions, knowledge, conversation, advice, translations, storytelling, math, etc.`;

    try {
      const response = await generateWithFallback(ai, {
        contents: `${recentHistory ? `Recent conversation:\n${recentHistory}\n\n` : ''}User says: "${message.trim()}"`,
        config: {
          systemInstruction,
          thinkingConfig: {thinkingLevel: ThinkingLevel.LOW},
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              reply: {
                type: Type.STRING,
                description: 'Natural, spoken-friendly response in 1-3 short sentences without markdown.',
              },
              detectedLanguage: {
                type: Type.STRING,
                description:
                  'One of en-IN, kn-IN, hi-IN, te-IN, ta-IN, ml-IN, mr-IN, bn-IN, gu-IN if detected, otherwise empty string.',
              },
              action: {
                type: Type.STRING,
                description:
                  'Action to trigger: NONE, CAPTURE_AND_DESCRIBE, DESCRIBE_SCENE, LIVE_CAMERA_ON, STOP_CAMERA, SWITCH_CAMERA, MUTE_CAMERA_VOICE, UNMUTE_CAMERA_VOICE, RUN_OCR, CALL_CONTACT, SAVE_CONTACT, PLAY_MUSIC, PLAY_DOWNLOADED_MUSIC, MEDIA_VOLUME_UP, MEDIA_VOLUME_DOWN, OPEN_YOUTUBE, OPEN_SPOTIFY, OPEN_GOOGLE, OPEN_CHROME, OPEN_WHATSAPP, OPEN_PHONE, OPEN_CONTACTS, OPEN_MAPS, OPEN_APP, WEB_SEARCH, OPEN_WEBSITE, EMERGENCY_SOS, READ_BATTERY, FLASHLIGHT_ON, FLASHLIGHT_OFF, SWITCH_LANGUAGE.',
              },
              targetName: {type: Type.STRING},
              phoneNumber: {type: Type.STRING},
              query: {type: Type.STRING},
              focus: {
                type: Type.STRING,
                description: 'Optional focus: left, right, center, obstacle, door, switchboard, or empty string.',
              },
              languageCode: {type: Type.STRING},
            },
            required: ['reply', 'action'],
          },
        },
      });

      const parsed = parseGeminiJsonPayload(response.text ?? '');
      res.json(parsed);
    } catch (err) {
      const formatted = formatFriendlyGeminiError(err);
      res.status(formatted.status).json({error: formatted.message});
    }
  });

  app.post('/api/agent/search', async (req, res) => {
    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error: 'GEMINI_API_KEY is not configured in the environment Secrets panel.',
      });
      return;
    }

    const {query, language = 'en-IN'} = (req.body ?? {}) as {
      query?: string;
      language?: string;
    };

    if (!query || typeof query !== 'string' || !query.trim()) {
      res.status(400).json({error: 'Search query is required.'});
      return;
    }

    const cleanQuery = query.trim();

    try {
      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: `Answer the following Google search query clearly in language "${language}" using 1 to 3 short spoken sentences suitable for text-to-speech (no markdown, no bullets, no URLs read aloud): ${cleanQuery}`,
        config: {
          tools: [{googleSearch: {}}],
          thinkingConfig: {thinkingLevel: ThinkingLevel.LOW},
        },
      });

      const chunks = response.candidates?.[0]?.groundingMetadata?.groundingChunks ?? [];
      const sources: {title: string; uri: string}[] = [];
      const seen = new Set<string>();
      for (const chunk of chunks) {
        const uri = chunk?.web?.uri;
        if (uri && (uri.startsWith('https://') || uri.startsWith('http://')) && !seen.has(uri)) {
          seen.add(uri);
          sources.push({
            title: chunk.web?.title || uri,
            uri,
          });
        }
      }

      res.json({
        query: cleanQuery,
        answer: (response.text ?? '').trim(),
        searchUrl: `https://www.google.com/search?q=${encodeURIComponent(cleanQuery)}`,
        sources: sources.slice(0, 5),
      });
    } catch (err) {
      const formatted = formatFriendlyGeminiError(err);
      res.status(formatted.status).json({
        error:
          formatted.status === 429
            ? 'Online Google summary quota is temporarily reached. Opening the Google search link in your browser instead.'
            : formatted.message,
        searchUrl: `https://www.google.com/search?q=${encodeURIComponent(cleanQuery)}`,
      });
    }
  });

  app.post('/api/agent/vision', async (req, res) => {
    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error: 'GEMINI_API_KEY is not configured in the environment Secrets panel.',
      });
      return;
    }

    const {
      imageBase64,
      mimeType = 'image/jpeg',
      language = 'en-IN',
      question = 'Describe clearly what is in this captured image for a blind user.',
      localDetectionsSummary = '',
    } = (req.body ?? {}) as {
      imageBase64?: string;
      mimeType?: string;
      language?: string;
      question?: string;
      localDetectionsSummary?: string;
    };

    if (!imageBase64 || typeof imageBase64 !== 'string') {
      res.status(400).json({error: 'imageBase64 is required.'});
      return;
    }

    const cleanBase64 = imageBase64.replace(/^data:[^;]+;base64,/, '');

    try {
      const response = await generateWithFallback(ai, {
        contents: {
          parts: [
            {
              inlineData: {
                mimeType,
                data: cleanBase64,
              },
            },
            {
              text: `You are SightMate AI assisting a blind user. Respond ONLY in language "${language}" in 2 short, clear spoken sentences (no markdown or bullets). Identify the main captured object(s), any people/vehicles/hazards and whether it is safer to move left or right, and read any prominent visible text. Local on-device summary: ${localDetectionsSummary || 'none'}. User question: ${question}`,
            },
          ],
        },
        config: {
          thinkingConfig: {thinkingLevel: ThinkingLevel.LOW},
        },
      });

      res.json({description: (response.text ?? '').trim()});
    } catch (err) {
      const formatted = formatFriendlyGeminiError(err);
      res.status(formatted.status).json({error: formatted.message});
    }
  });

  app.all('/api/*', (_req, res) => {
    res.status(404).json({error: 'Requested API endpoint does not exist.'});
  });

  if (isProduction) {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    app.get('/dev-sw.js', (_req, res) => {
      res.setHeader('Content-Type', 'application/javascript; charset=utf-8');
      res.setHeader('Cache-Control', 'no-store');
      res.send(`
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter((k) => k.startsWith('workbox-precache')).map((k) => caches.delete(k)));
    await self.registration.unregister();
    const clients = await self.clients.matchAll({type: 'window'});
    for (const client of clients) client.navigate(client.url);
  })());
});
      `.trim());
    });
    const {createServer: createViteServer} = await import('vite');
    const vite = await createViteServer({
      server: {middlewareMode: true, hmr: false, ws: false},
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`SightMate AI server listening on http://0.0.0.0:${PORT}`);
  });
}

void startServer();
