import { Component, type ErrorInfo, type ReactNode } from 'react';

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error?.message || 'Beklenmeyen bir uygulama hatası oluştu.',
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('Uygulama sınır hatası:', error, info);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="flex min-h-screen items-center justify-center bg-[#F5F6F8] p-6">
          <div className="max-w-lg rounded-md border border-[#E2E5EA] bg-white p-6">
            <h2 className="text-base font-semibold text-[#0F172A]">
              Oturum veya Veri Erişim Hatası
            </h2>
            <p className="mt-2 text-xs leading-relaxed text-[#475569]">
              İşlem sırasında bir hata oluştu. Lütfen oturumunuzu doğrulayıp sayfayı yenileyin.
            </p>
            <pre className="mt-3 max-h-40 overflow-auto rounded border border-[#E2E5EA] bg-[#F8FAFC] p-2.5 font-mono text-[11px] text-[#B91C1C]">
              {this.state.message}
            </pre>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="mt-4 rounded bg-[#0F172A] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[#1E293B]"
            >
              Sayfayı Yenile
            </button>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
