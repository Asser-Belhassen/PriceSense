/**
 * API Client for PriceSense Backend
 * Handles all HTTP requests to FastAPI backend
 */

const API_BASE_URL = '/api'

// Custom error classes
export class APIError extends Error {
    constructor(
        message: string,
        public statusCode: number,
        public errorCode?: string,
        public details?: any
    ) {
        super(message)
        this.name = 'APIError'
    }
}

export class NetworkError extends Error {
    constructor(message: string = 'Network connection failed') {
        super(message)
        this.name = 'NetworkError'
    }
}

export class AuthError extends Error {
    constructor(
        message: string = 'Authentication required',
        public statusCode: number = 401
    ) {
        super(message)
        this.name = 'AuthError'
    }
}

// ---------------------------------------------------------------------------
// Token management
// ---------------------------------------------------------------------------
//
// The token lives in the auth Zustand store (persisted to sessionStorage). The
// in-memory `accessToken` cache below is a fast-path mirror so tests (and the
// dev workflow before the store hydrates) still work without poking the store
// API on every request. Imported lazily to avoid a circular import between
// lib/api.ts and lib/store.ts.

let accessToken: string | null = null

function readTokenFromStore(): string | null {
    try {
        // Inline require so this file stays importable in non-browser test envs.
        // eslint-disable-next-line @typescript-eslint/no-require-imports
        const { useAuthStore } = require('./store') as typeof import('./store')
        return useAuthStore.getState().accessToken ?? null
    } catch {
        return null
    }
}

function writeTokenToStore(token: string | null): void {
    try {
        // eslint-disable-next-line @typescript-eslint/no-require-imports
        const { useAuthStore } = require('./store') as typeof import('./store')
        useAuthStore.getState().setAccessToken(token)
    } catch {
        // Store not available (e.g. SSR before hydration) — fall back to memory.
    }
}

export const setAccessToken = (token: string | null) => {
    accessToken = token
    writeTokenToStore(token)
}

export const getAccessToken = (): string | null => {
    if (accessToken) return accessToken
    // Rehydrate from the store after a page refresh.
    const fromStore = readTokenFromStore()
    if (fromStore) accessToken = fromStore
    return accessToken
}

// Base fetch wrapper
async function apiFetch(
    endpoint: string,
    options: RequestInit = {}
): Promise<any> {
    const url = `${API_BASE_URL}${endpoint}`

    // Use a mutable Record<string, string> so we can index by header name
    // under strict TS. fetch() accepts this shape for HeadersInit.
    const headers: Record<string, string> = {
        ...(options.headers as Record<string, string> | undefined),
    }

    // Only set Content-Type to JSON if not using FormData
    if (!(options.body instanceof FormData)) {
        headers['Content-Type'] = 'application/json'
    }

    const token = getAccessToken()
    if (token) {
        headers['Authorization'] = `Bearer ${token}`
    }

    try {
        const response = await fetch(url, {
            ...options,
            headers,
            credentials: 'include', // For refresh token cookies
        })

        // Handle non-JSON responses
        const contentType = response.headers.get('content-type')
        const isJson = contentType?.includes('application/json')

        if (!response.ok) {
            if (isJson) {
                const error = await response.json()
                throw new APIError(
                    error.message || 'Request failed',
                    response.status,
                    error.error_code,
                    error.details
                )
            } else {
                throw new APIError(
                    `Request failed with status ${response.status}`,
                    response.status
                )
            }
        }

        // Handle 204 No Content
        if (response.status === 204) {
            return null
        }

        return isJson ? await response.json() : await response.text()
    } catch (error) {
        if (error instanceof APIError) {
            throw error
        }
        if (error instanceof TypeError && error.message.includes('fetch')) {
            throw new NetworkError('Unable to connect to server')
        }
        throw error
    }
}

// Authentication API
//
// The backend issues httpOnly cookies (`fc_access`, `fc_refresh`) and returns
// `{ user, message }` rather than a token in the body. We still honor the
// legacy `access_token` shape for compatibility with older backends and the
// existing tests.
//
// The frontend never needs to read the JWT — every API call already runs with
// `credentials: 'include'`, so the browser attaches the cookies automatically.

function _syncUserToStore(user: unknown): void {
    if (!user || typeof user !== 'object') return
    try {
        // eslint-disable-next-line @typescript-eslint/no-require-imports
        const { useAuthStore } = require('./store') as typeof import('./store')
        useAuthStore.getState().setUser(user as never)
    } catch {
        // Store not available (SSR / tests) — silently skip.
    }
}

export const authApi = {
    async register(data: {
        email: string
        password: string
        name: string
    }) {
        const result = await apiFetch('/auth/register', {
            method: 'POST',
            body: JSON.stringify(data),
        })

        if (result?.access_token) setAccessToken(result.access_token)
        if (result?.user) _syncUserToStore(result.user)

        return result
    },

    async login(data: { email: string; password: string }) {
        const result = await apiFetch('/auth/login', {
            method: 'POST',
            body: JSON.stringify(data),
        })

        if (result?.access_token) setAccessToken(result.access_token)
        if (result?.user) _syncUserToStore(result.user)

        return result
    },

    async logout() {
        try {
            await apiFetch('/auth/logout', {
                method: 'POST',
            })
        } finally {
            setAccessToken(null)
            try {
                // eslint-disable-next-line @typescript-eslint/no-require-imports
                const { useAuthStore } = require('./store') as typeof import('./store')
                useAuthStore.getState().logout()
            } catch {
                // ignore
            }
        }
    },

    async refreshToken() {
        const result = await apiFetch('/auth/refresh', {
            method: 'POST',
        })
        if (result?.access_token) setAccessToken(result.access_token)
        if (result?.user) _syncUserToStore(result.user)
        return result
    },

    async getCurrentUser() {
        const result = await apiFetch('/auth/me')
        if (result?.user) _syncUserToStore(result.user)
        return result
    },
}

// Profile API
export const profileApi = {
    async createOrUpdate(data: {
        monthly_income: number
        monthly_expenses: number
        current_debt: number
        savings: number
        credit_score_range: string
        risk_tolerance: string
    }) {
        return await apiFetch('/profile', {
            method: 'POST',
            body: JSON.stringify(data),
        })
    },

    async get() {
        return await apiFetch('/profile')
    },

    async getFinancialHealth() {
        return await apiFetch('/profile/health')
    },

    async getFinancialAnalysis() {
        return await apiFetch('/profile/health')
    },
}

// Search API
export const searchApi = {
    async search(data: {
        query: string
        search_type?: 'text' | 'image' | 'hybrid'
        user_profile?: any
        max_results?: number
        image_base64?: string
        filters?: {
            min_price?: number
            max_price?: number
            categories?: string[]
            category?: string
            brands?: string[]
            min_rating?: number
            in_stock_only?: boolean
            financing_available?: boolean
        }
        sort_by?: 'relevance' | 'price_asc' | 'price_desc' | 'affordability' | 'rating'
        page?: number
        page_size?: number
    }) {
        const formData = new FormData()
        formData.append('query', data.query)
        
        if (data.max_results) {
            formData.append('max_results', data.max_results.toString())
        }
        
        if (data.user_profile) {
            formData.append('user_profile', JSON.stringify(data.user_profile))
        }
        
        // Default to true as per backend Form param
        formData.append('include_alternatives', 'true')

        // Note: Frontend currently doesn't provide image file here, 
        // but if it did it would be formData.append('image', file)

        return await apiFetch('/search', {
            method: 'POST',
            body: formData,
        })
    },

    async recordInteraction(data: {
        product_id: string
        interaction_type: 'view' | 'click' | 'add_to_cart' | 'purchase' | 'dismiss'
        trace_id: string
        metadata?: any
    }) {
        return await apiFetch('/search/interaction', {
            method: 'POST',
            body: JSON.stringify(data),
        })
    },
}

// Trace API
export const traceApi = {
    async getTrace(traceId: string) {
        return await apiFetch(`/trace/${traceId}`)
    },

    async getUserTraces(page: number = 1, pageSize: number = 10) {
        return await apiFetch(`/trace?page=${page}&page_size=${pageSize}`)
    },
}

// Health API
export const healthApi = {
    async check() {
        return await apiFetch('/health')
    },

    async ready() {
        return await apiFetch('/health/ready')
    },
}

// Interaction API
export const interactionApi = {
    async track(data: {
        user_id: string
        product_id: string
        action: 'view' | 'click' | 'add_to_cart' | 'purchase' | 'dismiss'
        metadata?: any
    }) {
        return await apiFetch('/search/interaction', {
            method: 'POST',
            body: JSON.stringify({
                product_id: data.product_id,
                interaction_type: data.action,
                trace_id: data.user_id,
                metadata: data.metadata,
            }),
        })
    },
}
