#include "WsfUbfProcessor.hpp"

#include "UtMemory.hpp"
#include "WsfApplication.hpp"
#include "WsfApplicationExtension.hpp"
#include "WsfPlugin.hpp"
#include "WsfProcessorTypes.hpp"
#include "WsfScenario.hpp"
#include "WsfScenarioExtension.hpp"

namespace
{
class ScenarioExtension : public WsfScenarioExtension
{
public:
   void AddedToScenario() override
   {
      WsfScenario& scenario = GetScenario();
      WsfProcessorTypes::Get(scenario).AddCoreType(
         "WSF_UBF_PROCESSOR", ut::make_unique<WsfUbfProcessor>(scenario));
   }
};

class ApplicationExtension : public WsfApplicationExtension
{
public:
   void ScenarioCreated(WsfScenario& scenario) override
   {
      scenario.RegisterExtension(GetExtensionName(), ut::make_unique<ScenarioExtension>());
   }
};
}

extern "C"
{
UT_PLUGIN_EXPORT void WsfPluginVersion(UtPluginVersion& version)
{
   version = UtPluginVersion(WSF_PLUGIN_API_MAJOR_VERSION,
                             WSF_PLUGIN_API_MINOR_VERSION,
                             WSF_PLUGIN_API_COMPILER_STRING);
}

UT_PLUGIN_EXPORT void WsfPluginSetup(WsfApplication& application)
{
   if (!application.ExtensionIsRegistered("wsf_ubf"))
   {
      application.RegisterExtension("wsf_ubf", ut::make_unique<ApplicationExtension>());
   }
}
}
