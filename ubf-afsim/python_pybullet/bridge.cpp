#include "ubf_core.hpp"
#include "tinyxml2.h"
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

// Local line-delimited XML transport; all decision logic stays in ubf_core.cpp.
std::string Required(const tinyxml2::XMLElement& node, const char* key)
{
   const char* value = node.Attribute(key);
   if (!value) { throw std::runtime_error(std::string("missing field: ") + key); }
   return value;
}

double Number(const tinyxml2::XMLElement& node, const char* key)
{
   double value = 0;
   if (node.QueryDoubleAttribute(key, &value) != tinyxml2::XML_SUCCESS || !std::isfinite(value))
      throw std::runtime_error(std::string("invalid number: ") + key);
   return value;
}

void Send(const tinyxml2::XMLDocument& doc)
{
   tinyxml2::XMLPrinter printer(nullptr, true);
   doc.Print(&printer);
   std::cout << printer.CStr() << std::endl;
}

int main(int argc, char** argv)
{
   try
   {
      if (argc != 2 && argc != 5) { throw std::runtime_error("usage: ubf_bridge model.xml [rules|train|frozen q_directory seed]"); }
      ubf::LearningConfig learning;
      std::string qDirectory;
      if (argc == 5)
      {
         const std::string mode = argv[2];
         if (mode != "rules" && mode != "train" && mode != "frozen")
            throw std::runtime_error("invalid learning mode");
         learning.enabled = mode != "rules";
         learning.updateEnabled = mode == "train";
         learning.epsilon = mode == "train" ? 0.20 : 0.0;
         learning.seed = static_cast<unsigned>(std::stoul(argv[4]));
         qDirectory = argv[3];
      }
      std::map<std::string, std::unique_ptr<ubf::Controller>> controllers;
      std::string line;
      while (std::getline(std::cin, line))
      {
         tinyxml2::XMLDocument request;
         if (request.Parse(line.c_str()) != tinyxml2::XML_SUCCESS)
            throw std::runtime_error("invalid request XML");
         const auto* root = request.RootElement();
         if (!root || std::string(root->Name()) != "tick")
            throw std::runtime_error("expected tick");
         ubf::CognitionInput input;
         input.time = Number(*root, "time");
         input.agentId = Required(*root, "agent");
         if (input.agentId.empty() || input.agentId.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos)
            throw std::runtime_error("invalid agent id");
         auto& pointer = controllers[input.agentId];
         if (!pointer)
         {
            auto config = learning;
            config.seed += static_cast<unsigned>(controllers.size());
            pointer.reset(new ubf::Controller(argv[1], config, qDirectory.empty() ? "" : qDirectory + "/" + input.agentId + ".q.tsv"));
         }
         auto& controller = *pointer;
         input.currentTask = Required(*root, "task");
         input.currentGoal = Required(*root, "goal");
         for (const auto* node = root->FirstChildElement(); node; node = node->NextSiblingElement())
         {
            const std::string type = node->Name();
            if (type == "flag") { input.flags[Required(*node, "key")] = Number(*node, "value") != 0; }
            else if (type == "value") { input.values[Required(*node, "key")] = Number(*node, "value"); }
            else if (type == "attribute") { input.attributes[Required(*node, "key")] = Required(*node, "value"); }
            else if (type == "capability") { input.capabilities.insert(Required(*node, "value")); }
            else if (type == "event") { input.events.push_back(Required(*node, "value")); }
            else if (type == "feedback")
            {
               ubf::ExecutionFeedback feedback;
               feedback.actionId = Required(*node, "id");
               feedback.status = Number(*node, "accepted") != 0 ? ubf::ActionStatus::Executing : ubf::ActionStatus::Failed;
               feedback.detail = Required(*node, "detail");
               feedback.reward = node->Attribute("reward") ? Number(*node, "reward") : 0;
               controller.ReportExecution(feedback);
            }
            else { throw std::runtime_error("unknown request field: " + type); }
         }
         controller.Submit(input);
         const auto trace = controller.Tick(input.time);
         tinyxml2::XMLDocument response;
         auto* result = response.NewElement("result");
         response.InsertEndChild(result);
         for (const auto& action : trace.selected.actions)
         {
            auto* node = response.NewElement("action");
            node->SetAttribute("id", action.actionId.c_str());
            node->SetAttribute("behavior", action.sourceBehaviorId.c_str());
            node->SetAttribute("type", action.standardActionType.c_str());
            node->SetAttribute("target", action.targetId.c_str());
            node->SetAttribute("valid_until", action.validUntil);
            for (const auto& parameter : action.parameters)
            {
               auto* value = response.NewElement("parameter");
               value->SetAttribute("key", parameter.first.c_str());
               value->SetAttribute("value", parameter.second);
               node->InsertEndChild(value);
            }
            result->InsertEndChild(node);
         }
         auto* log = response.NewElement("trace");
         log->SetText(trace.ToLine().c_str());
         result->InsertEndChild(log);
         Send(response);
      }
      for (const auto& item : controllers) { item.second->SaveQTable(); }
      return 0;
   }
   catch (const std::exception& error)
   {
      tinyxml2::XMLDocument doc;
      auto* node = doc.NewElement("error");
      node->SetText(error.what());
      doc.InsertEndChild(node);
      Send(doc);
      return 1;
   }
}
