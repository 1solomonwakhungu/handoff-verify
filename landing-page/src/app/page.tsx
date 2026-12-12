import { ComparisonSection } from "@/components/comparison-section";
import { LandingPage } from "@/components/landing-page";
import { SpecsTableSection } from "@/components/specs-table-section";
import { FAQ_ITEMS, SITE_URL } from "@/lib/content";
import {
  buildFaqPageSchema,
  buildSoftwareApplicationSchema,
  serializeJsonLd,
} from "@/lib/structured-data";

export default function HomePage() {
  const softwareJsonLd = serializeJsonLd(
    buildSoftwareApplicationSchema(SITE_URL)
  );
  const faqJsonLd = serializeJsonLd(buildFaqPageSchema(FAQ_ITEMS));

  return (
    <>
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: softwareJsonLd }}
      />
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: faqJsonLd }}
      />
      <LandingPage
        specsSlot={<SpecsTableSection />}
        comparisonSlot={<ComparisonSection showComparePageLink />}
      />
    </>
  );
}
