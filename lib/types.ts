/**
 * Shared TypeScript types for PriceSense / FinCommerce Engine
 */

// ============================================================================
// User Profile
// ============================================================================
export interface UserProfile {
    id: string
    user_id?: string
    name?: string
    email?: string
    monthly_income: number
    monthly_expenses: number
    current_debt: number
    savings: number
    credit_score: number
    risk_tolerance: string
    preferred_categories?: string[]
    created_at?: string
    updated_at?: string
}

// ============================================================================
// Financial Analysis
// ============================================================================
export interface FinancialAnalysis {
    user_id: string
    debt_to_income_ratio: number
    disposable_income: number
    safe_purchase_limit: number
    emergency_fund_months: number
    dti_status: 'healthy' | 'moderate' | 'high' | 'critical'
    emergency_fund_status: 'excellent' | 'adequate' | 'low' | 'none'
    overall_health: 'excellent' | 'good' | 'fair' | 'poor'
    recommendations: string[]
    monthly_budget_remaining: number
    max_affordable_monthly_payment: number
}

// ============================================================================
// Recommendation / Product
// ============================================================================
export interface Product {
    product_id: string
    name: string
    brand: string
    category: string
    price: number
    original_price?: number
    image_url?: string
    description?: string
    rating: number
    reviews_count?: number
    in_stock?: boolean
    url?: string
}

export interface Affordability {
    can_afford_cash: boolean
    can_afford_financing: boolean
    risk_level: string
    recommendation: string
    monthly_payment?: number
    financing_months?: number
    pti_ratio?: number
    dti_impact?: number
    emergency_fund_impact?: number
    [key: string]: any
}

export interface Explanation {
    text: string
    trust: number
    verified: boolean
    violations: string[]
    used_llm: boolean
    type: string
    key_factors?: string[]
    [key: string]: any
}

export interface Recommendation {
    id?: string
    rank?: number
    product: Product
    affordability: Affordability
    explanation: Explanation
    scores: {
        thompson: number
        financial: number
        ragas: number
        [key: string]: number
    }
    final_score: number
    alternatives?: Recommendation[]
}

// ============================================================================
// Product Categories
// ============================================================================
export const PRODUCT_CATEGORIES = [
    "Electronics",
    "Computers & Laptops",
    "Smartphones & Tablets",
    "Audio & Headphones",
    "Gaming",
    "Home Appliances",
    "Kitchen Appliances",
    "Furniture",
    "Clothing & Fashion",
    "Sports & Outdoors",
    "Health & Wellness",
    "Beauty & Personal Care",
    "Books & Education",
    "Toys & Kids",
    "Automotive",
    "Office Supplies",
    "Smart Home",
    "Photography & Video",
    "Musical Instruments",
    "Garden & Outdoor",
] as const

export type ProductCategory = typeof PRODUCT_CATEGORIES[number]

// ============================================================================
// Search
// ============================================================================
export interface SearchRequest {
    query: string
    search_type?: 'text' | 'image' | 'hybrid'
    filters?: SearchFilters
    sort_by?: SortOption
    page?: number
    page_size?: number
}

export interface SearchFilters {
    min_price?: number
    max_price?: number
    categories?: string[]
    brands?: string[]
    min_rating?: number
    in_stock_only?: boolean
}

export type SortOption = 'relevance' | 'price_asc' | 'price_desc' | 'affordability' | 'rating'

export interface SearchResponse {
    results: Recommendation[]
    alternatives: Recommendation[]
    trace_id: string
    total_results: number
    query: string
    processing_time_ms: number
}

// ============================================================================
// Trace
// ============================================================================
export interface AgentTrace {
    trace_id: string
    user_id: string
    query: string
    timestamp: string
    agents: AgentStep[]
    total_time_ms: number
}

export interface AgentStep {
    agent_name: string
    status: 'success' | 'error' | 'skipped'
    duration_ms: number
    input_summary?: string
    output_summary?: string
    metadata?: Record<string, any>
}
