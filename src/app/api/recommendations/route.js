import { NextResponse } from 'next/server';
import { getRecommendations } from '@/lib/recommendation-client';
import { buildRecommendationRequest } from '@/lib/recommendation-request';

export async function POST(request) {
  try {
    const { payload, error } = buildRecommendationRequest(await request.json());
    if (error) return NextResponse.json({ error }, { status: 400 });
    return NextResponse.json(await getRecommendations(payload));
  } catch (error) { return NextResponse.json({ error: error.message || 'Recommendations are unavailable.' }, { status: error.status && error.status < 500 ? error.status : 503 }); }
}
