/**
 * Global State Management for PriceSense
 * Using Zustand for simple and efficient state management
 */
import { create } from 'zustand'
import { createJSONStorage, persist } from 'zustand/middleware'

// Auth Store
interface User {
    id: string
    email: string
    name: string
    role: string
    created_at: string
    has_profile: boolean
}

interface AuthState {
    user: User | null
    accessToken: string | null
    isAuthenticated: boolean
    isLoading: boolean
    setUser: (user: User | null) => void
    setAccessToken: (token: string | null) => void
    setLoading: (loading: boolean) => void
    logout: () => void
}

// Auth state lives in sessionStorage rather than localStorage so the token
// is scoped to the browser tab and dies on tab close. This shrinks the XSS
// blast radius compared to localStorage, while still surviving page refreshes.
// The long-term fix is httpOnly cookies set by the backend — tracked as a
// follow-up in CONTRIBUTING.md / SECURITY.md.
const authStorage = typeof window !== 'undefined' ? sessionStorage : undefined

export const useAuthStore = create<AuthState>()(
    persist(
        (set) => ({
            user: null,
            accessToken: null,
            isAuthenticated: false,
            isLoading: false,
            setUser: (user) =>
                set({
                    user,
                    isAuthenticated: !!user,
                }),
            setAccessToken: (token) => set({ accessToken: token }),
            setLoading: (loading) => set({ isLoading: loading }),
            logout: () =>
                set({
                    user: null,
                    accessToken: null,
                    isAuthenticated: false,
                }),
        }),
        {
            name: 'auth-storage',
            storage: createJSONStorage(() => authStorage ?? sessionStorage),
            // Don't persist transient loading state.
            partialize: (state) => ({
                user: state.user,
                accessToken: state.accessToken,
                isAuthenticated: state.isAuthenticated,
            }),
        }
    )
)

// Profile Store
interface Profile {
    id: string
    user_id: string
    monthly_income: number
    monthly_expenses: number
    current_debt: number
    savings: number
    credit_score: number
    risk_tolerance: string
    preferred_categories?: string[]
    created_at: string
    updated_at: string
}

interface FinancialHealth {
    user_id: string
    debt_to_income_ratio: number
    disposable_income: number
    safe_purchase_limit: number
    emergency_fund_months: number
    dti_status: string
    emergency_fund_status: string
    overall_health: string
    recommendations: string[]
}

interface FinancialAnalysisState {
    disposable_income: number
    safe_spending_limit: number
    dti_ratio: number
    dti_status: string
    credit_rating: string
    emergency_fund_months: number
    emergency_fund_status: string
    financing_eligible: boolean
    max_monthly_payment: number
    overall_health: string
    recommendations: string[]
}

interface ProfileState {
    profile: Profile | null
    financialHealth: FinancialHealth | null
    financialAnalysis: FinancialAnalysisState | null
    setProfile: (profile: Profile | null) => void
    setFinancialHealth: (health: FinancialHealth | null) => void
    setFinancialAnalysis: (analysis: FinancialAnalysisState | null) => void
    clearProfile: () => void
}

export const useProfileStore = create<ProfileState>()(
    persist(
        (set) => ({
            profile: null,
            financialHealth: null,
            financialAnalysis: null,
            setProfile: (profile) => set({ profile }),
            setFinancialHealth: (health) => set({ financialHealth: health }),
            setFinancialAnalysis: (analysis) => set({ financialAnalysis: analysis }),
            clearProfile: () =>
                set({
                    profile: null,
                    financialHealth: null,
                    financialAnalysis: null,
                }),
        }),
        {
            name: 'profile-storage',
        }
    )
)

// Helper functions
export function generateUserId(): string {
    return 'user_' + Math.random().toString(36).substring(2, 15) + Date.now().toString(36)
}

export function calculateDisposableIncome(income: number, expenses: number): number {
    return Math.max(0, income - expenses)
}

// Search Store
interface SearchFilters {
    min_price?: number
    max_price?: number
    categories?: string[]
    brands?: string[]
    min_rating?: number
    in_stock_only: boolean
}

interface SearchState {
    query: string
    filters: SearchFilters
    sortBy: 'relevance' | 'price_asc' | 'price_desc' | 'affordability' | 'rating'
    searchType: 'text' | 'image' | 'hybrid'
    isSearching: boolean
    isLoading: boolean
    error: string | null
    results: any
    alternatives: any[]
    traceId: string | null
    setQuery: (query: string) => void
    setFilters: (filters: Partial<SearchFilters>) => void
    setSortBy: (sortBy: SearchState['sortBy']) => void
    setSearchType: (type: SearchState['searchType']) => void
    setSearching: (searching: boolean) => void
    setLoading: (loading: boolean) => void
    setError: (error: string | null) => void
    setResults: (results: any, alternatives?: any[], traceId?: string) => void
    clearResults: () => void
}

export const useSearchStore = create<SearchState>((set) => ({
    query: '',
    filters: {
        in_stock_only: true,
    },
    sortBy: 'relevance',
    searchType: 'text',
    isSearching: false,
    isLoading: false,
    error: null,
    results: null,
    alternatives: [],
    traceId: null,
    setQuery: (query) => set({ query }),
    setFilters: (filters) =>
        set((state) => ({
            filters: { ...state.filters, ...filters },
        })),
    setSortBy: (sortBy) => set({ sortBy }),
    setSearchType: (type) => set({ searchType: type }),
    setSearching: (searching) => set({ isSearching: searching }),
    setLoading: (loading) => set({ isLoading: loading, isSearching: loading }),
    setError: (error) => set({ error, isLoading: false, isSearching: false }),
    setResults: (results, alternatives = [], traceId = '') =>
        set({
            results,
            alternatives,
            traceId,
            isSearching: false,
            isLoading: false,
            error: null,
        }),
    clearResults: () =>
        set({
            results: null,
            alternatives: [],
            traceId: null,
            error: null,
        }),
}))

// Recent Searches Store
interface RecentSearch {
    query: string
    timestamp: number
    resultCount?: number
}

interface RecentSearchState {
    searches: RecentSearch[]
    addSearch: (search: RecentSearch) => void
    clearSearches: () => void
}

export const useRecentSearchStore = create<RecentSearchState>()(
    persist(
        (set) => ({
            searches: [],
            addSearch: (search) =>
                set((state) => ({
                    searches: [search, ...state.searches.filter(s => s.query !== search.query)].slice(0, 20),
                })),
            clearSearches: () => set({ searches: [] }),
        }),
        {
            name: 'recent-searches-storage',
        }
    )
)

// UI Store (for modals, toasts, etc.)
interface UIState {
    authDialogOpen: boolean
    authDialogMode: 'login' | 'register'
    profileDialogOpen: boolean
    traceDialogOpen: boolean
    selectedTraceId: string | null
    setAuthDialog: (open: boolean, mode?: 'login' | 'register') => void
    setProfileDialog: (open: boolean) => void
    setTraceDialog: (open: boolean, traceId?: string | null) => void
}

export const useUIStore = create<UIState>((set) => ({
    authDialogOpen: false,
    authDialogMode: 'login',
    profileDialogOpen: false,
    traceDialogOpen: false,
    selectedTraceId: null,
    setAuthDialog: (open, mode = 'login') =>
        set({
            authDialogOpen: open,
            authDialogMode: mode,
        }),
    setProfileDialog: (open) => set({ profileDialogOpen: open }),
    setTraceDialog: (open, traceId = null) =>
        set({
            traceDialogOpen: open,
            selectedTraceId: traceId,
        }),
}))
