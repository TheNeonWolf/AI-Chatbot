export interface ChatApiResponse {
  response: string;
  intent: string | null;
  confidence: number | null;
  recognized: boolean;
  rejected_intent?: string | null;
}

export interface PredictionMeta {
  intent: string | null;
  confidence: number | null;
  recognized: boolean;
  rejectedIntent: string | null;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: number;
  meta?: PredictionMeta;
  error?: boolean;
}

export interface Conversation {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: Message[];
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  intent_count: number;
  confidence_threshold: number | null;
  model_status?: string;
  detail?: string | null;
}
