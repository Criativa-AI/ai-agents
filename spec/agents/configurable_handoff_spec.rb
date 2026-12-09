# frozen_string_literal: true

require "spec_helper"

RSpec.describe Agents::Runner do
  let(:main) { Agents::Agent.new(name: "Main", instructions: "Route requests") }
  let(:specialist) { Agents::Agent.new(name: "Specialist", instructions: "Handle billing") }

  it "filters a custom handoff by execution context without changing the relationship" do
    factory = lambda do |source_agent:, target_agent:|
      Agents::HandoffTool.new(
        target_agent, name: "custom_transfer", description: "Confirmed facts from #{source_agent.name}"
      )
    end
    main.register_handoff(specialist, tool_factory: factory)
    enabled = ->(_source, _target, context) { !context.context[:blocked] }
    runner = described_class.new
    configuration = { enabled: enabled }
    blocked_context = Agents::RunContext.new({ blocked: true })

    blocked = runner.send(:build_agent_tools, main, blocked_context, handoff_config: configuration)
    fresh = runner.send(:build_agent_tools, main, Agents::RunContext.new({}), handoff_config: configuration)

    expect(blocked).to be_empty
    expect(fresh.map { |tool| [tool.name, tool.description] }).to eq([["custom_transfer", "Confirmed facts from Main"]])
  end

  it "configures a default handoff result while preserving first accepted handoff semantics" do
    tool = Agents::HandoffTool.new(
      specialist,
      source_agent: main,
      description: ->(target) { "Delegate to #{target.name}" },
      result_message: ->(source, target) { "#{source.name} handed over to #{target.name}" }
    )
    run_context = Agents::RunContext.new({})
    context = instance_double(Agents::ToolContext, run_context: run_context)

    expect(tool.description).to eq("Delegate to Specialist")
    expect(tool.perform(context)).to eq("Main handed over to Specialist")
    expect(tool.perform(context)).to include("already pending")
    expect(run_context.context[:pending_handoff][:target_agent]).to eq(specialist)
  end

  it "keeps the handoff budget available when custom result rendering raises" do
    message = ->(*) { raise ArgumentError, "Unable to render transfer result" }
    tool = Agents::HandoffTool.new(specialist, result_message: message)
    run_context = Agents::RunContext.new({})
    context = instance_double(Agents::ToolContext, run_context: run_context)

    expect { tool.perform(context) }.to raise_error(ArgumentError, "Unable to render transfer result")
    expect(run_context.context).not_to have_key(:pending_handoff)
    expect(run_context.execution_budget.snapshot.fetch(:handoffs)).to eq(0)
  end
end
